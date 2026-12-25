"""Offline batch job: precompute next week's recommendations and write them to SQLite for the API.

This is the usual way retailers serve this kind of model: the heavy work (candidates, features,
LightGBM) runs once in a batch, and the website only does an indexed lookup per request.

1. Retrain the ranker on the 4 most recent weeks, so it has seen everything up to the end of the data.
2. For every customer active in the last 26 weeks, generate candidates as of the day after the
   data ends, score them, and keep the top 12. This runs in chunks of customers to bound memory.
3. Everyone else (lapsed or brand-new customers) gets their age group's trending list. For them
   the only candidates would be that same list, so ranking would add nothing.
4. Write one SQLite file. It's built under a temporary name and renamed at the end, so the API never
   sees a half-written database.
"""

import sqlite3
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from fashion_recommender import candidates as cg
from fashion_recommender import features as ft
from fashion_recommender import ranker
from fashion_recommender.config import SERVING_DIR, K

DB_PATH = SERVING_DIR / "recommendations.db"
ACTIVE_DAYS = 182
HISTORY_SHOWN = 12

# When several sources proposed an item, the first one listed explains it best on the page.
REASON_ORDER = ("repurchase", "variants", "bought_together", "trending")

ARTICLE_COLUMNS = ["article_id", "prod_name", "product_type_name", "product_group_name", "colour_group_name",
                   "department_name", "index_group_name", "section_name", "detail_desc"]


@dataclass(frozen=True)
class BatchResult:
    cutoff: date
    personalized: pl.DataFrame   # customer_idx, rank, article_id, score, reason
    fallback: pl.DataFrame       # bucket, rank, article_id
    active: list[int]


def next_week_start(transactions: pl.DataFrame) -> date:
    """The first day after the data ends: the start of the week being predicted."""
    return transactions.get_column("t_dat").max() + timedelta(days=1)


def active_customers(transactions: pl.DataFrame, cutoff: date, days: int = ACTIVE_DAYS) -> list[int]:
    return cg.history(transactions, cutoff, days).get_column("customer_idx").unique().sort().to_list()


def fallback_lists(transactions: pl.DataFrame, cutoff: date, customer_info: pl.DataFrame,
                   k: int = K) -> pl.DataFrame:
    """Top-k trending per age bucket, plus an overall list for buckets with too few sales."""
    by_bucket = cg.trending_lists(transactions, cutoff, customer_info, n=k)
    overall = (
        cg.history(transactions, cutoff, 7).group_by("article_id").agg(pl.len().cast(pl.Float32).alias("score"))
        .sort(["score", "article_id"], descending=[True, False]).head(k)
        .with_columns(bucket=pl.lit("all"))
        .select("bucket", "article_id", "score")
    )
    return (
        pl.concat([by_bucket, overall])
        .with_columns(pl.col("score").rank("ordinal", descending=True).over("bucket").cast(pl.UInt8).alias("rank"))
        .select("bucket", "rank", pl.col("article_id").cast(pl.Int32))
        .sort("bucket", "rank")
    )


def reason(df: pl.DataFrame) -> pl.Expr:
    """The source that best explains why an item was recommended."""
    expr = pl.lit(None, pl.String)
    for name in reversed(REASON_ORDER):
        if f"{name}_rank" in df.columns:
            expr = pl.when(pl.col(f"{name}_rank").is_not_null()).then(pl.lit(name)).otherwise(expr)
    return expr


def score_chunk(model, transactions: pl.DataFrame, cutoff: date, customers: Sequence[int],
                articles: pl.DataFrame, customer_info: pl.DataFrame, config: ranker.RankerConfig,
                k: int = K) -> pl.DataFrame:
    """Candidates -> features -> model scores -> each customer's top k, for one chunk of customers."""
    cands = cg.generate(transactions, cutoff, customers, articles, customer_info, config.candidates)
    feats = ft.build(transactions, cutoff, cands, articles, customer_info)
    scores = model.booster_.predict(ranker._matrix(feats, model.feature_name_))
    return (
        feats.select("customer_idx", "article_id", reason(feats).alias("reason"))
        .with_columns(pl.Series("score", scores, pl.Float32))
        .sort(["customer_idx", "score", "article_id"], descending=[False, True, False])
        .group_by("customer_idx", maintain_order=True).head(k)
        .with_columns(pl.int_range(1, pl.len() + 1, dtype=pl.UInt8).over("customer_idx").alias("rank"))
        .select("customer_idx", "rank", "article_id", "score", "reason")
    )


def top_up(personal: pl.DataFrame, customers: Sequence[int], customer_info: pl.DataFrame,
           fallback: pl.DataFrame, k: int = K) -> pl.DataFrame:
    """Fill any customer with fewer than k ranked items from their age group's trending list."""
    short = personal.group_by("customer_idx").len().filter(pl.col("len") < k)
    missing = set(customers) - set(personal.get_column("customer_idx").unique().to_list())
    needy = short.get_column("customer_idx").to_list() + sorted(missing)
    if not needy:
        return personal
    buckets = (
        pl.DataFrame({"customer_idx": needy}, schema={"customer_idx": pl.UInt32})
        .join(customer_info.select("customer_idx", cg.age_bucket(pl.col("age")).alias("bucket")),
              on="customer_idx", how="left")
        .with_columns(pl.col("bucket").fill_null("unknown"))
    )
    extra = (
        buckets.join(fallback, on="bucket")
        .join(personal.select("customer_idx", "article_id"), on=["customer_idx", "article_id"], how="anti")
        .select("customer_idx", "article_id", pl.lit(None, pl.Float32).alias("score"),
                pl.lit("trending").alias("reason"), (pl.col("rank").cast(pl.Int32) + 1000).alias("_order"))
    )
    merged = pl.concat([personal.with_columns(pl.col("rank").cast(pl.Int32).alias("_order")).drop("rank"), extra],
                       how="diagonal_relaxed")
    return (
        merged.sort("customer_idx", "_order").group_by("customer_idx", maintain_order=True).head(k)
        .with_columns(pl.int_range(1, pl.len() + 1, dtype=pl.UInt8).over("customer_idx").alias("rank"))
        .select("customer_idx", "rank", "article_id", "score", "reason")
    )


def _chunks(items: Sequence[int], size: int) -> Iterable[Sequence[int]]:
    for i in range(0, len(items), size):
        yield items[i:i + size]


def run(transactions: pl.DataFrame, articles: pl.DataFrame, customer_info: pl.DataFrame,
        config: ranker.RankerConfig, chunk_size: int = 100_000, cache: bool = True, model=None,
        log=lambda msg: print(msg, flush=True)) -> BatchResult:
    cutoff = next_week_start(transactions)
    if model is None:
        log(f"Retraining on the {config.train_weeks} weeks before {cutoff}...")
        t = time.perf_counter()
        train_df = ranker.build_training_set(transactions, cutoff, articles, customer_info, config, cache=cache)
        model = ranker.train(train_df, config)
        log(f"  trained on {train_df.height:,} rows ({time.perf_counter() - t:.0f}s)")

    active = active_customers(transactions, cutoff)
    fallback = fallback_lists(transactions, cutoff, customer_info)
    log(f"Scoring {len(active):,} customers active in the last {ACTIVE_DAYS} days, "
        f"in chunks of {chunk_size:,}...")
    parts = []
    for i, chunk in enumerate(_chunks(active, chunk_size), start=1):
        t = time.perf_counter()
        parts.append(score_chunk(model, transactions, cutoff, chunk, articles, customer_info, config))
        log(f"  chunk {i}: {len(chunk):,} customers ({time.perf_counter() - t:.0f}s)")
    empty = pl.DataFrame(schema={"customer_idx": pl.UInt32, "rank": pl.UInt8, "article_id": pl.Int32,
                                 "score": pl.Float32, "reason": pl.String})
    personal = pl.concat(parts) if parts else empty
    personal = top_up(personal, active, customer_info, fallback)
    return BatchResult(cutoff, personal, fallback, active)


# --------------------------------------------------------------------------- writing


def pick_demo_customers(transactions: pl.DataFrame, active: Sequence[int], n: int, seed: int = 0,
                        min_items: int = 6) -> list[int]:
    """A reproducible sample of active customers with enough history to make an interesting page."""
    rich = (
        transactions.filter(pl.col("customer_idx").is_in(active))
        .group_by("customer_idx").agg(pl.col("article_id").n_unique().alias("items"))
        .filter(pl.col("items") >= min_items)
        .get_column("customer_idx").sort().to_numpy()
    )
    if len(rich) == 0:
        return []
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(rich, size=min(n, len(rich)), replace=False).tolist())


def recent_purchases(transactions: pl.DataFrame, n: int = HISTORY_SHOWN) -> pl.DataFrame:
    """Each customer's n most recently bought distinct items, newest first."""
    return (
        transactions.group_by("customer_idx", "article_id").agg(pl.col("t_dat").max().alias("t_dat"))
        .sort(["customer_idx", "t_dat", "article_id"], descending=[False, True, False])
        .group_by("customer_idx", maintain_order=True).head(n)
    )


SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE customers (
    customer_id TEXT PRIMARY KEY, customer_idx INTEGER NOT NULL, age REAL, bucket TEXT NOT NULL,
    personalized INTEGER NOT NULL, demo INTEGER NOT NULL
) WITHOUT ROWID;
CREATE TABLE articles (
    article_id INTEGER PRIMARY KEY, prod_name TEXT, product_type_name TEXT, product_group_name TEXT,
    colour_group_name TEXT, department_name TEXT, index_group_name TEXT, section_name TEXT, detail_desc TEXT
);
CREATE TABLE recommendations (
    customer_idx INTEGER NOT NULL, rank INTEGER NOT NULL, article_id INTEGER NOT NULL, score REAL, reason TEXT,
    PRIMARY KEY (customer_idx, rank)
) WITHOUT ROWID;
CREATE TABLE fallback (
    bucket TEXT NOT NULL, rank INTEGER NOT NULL, article_id INTEGER NOT NULL, PRIMARY KEY (bucket, rank)
) WITHOUT ROWID;
CREATE TABLE purchases (
    customer_idx INTEGER NOT NULL, article_id INTEGER NOT NULL, t_dat TEXT NOT NULL,
    PRIMARY KEY (customer_idx, article_id)
) WITHOUT ROWID;
"""


def _insert(con: sqlite3.Connection, table: str, df: pl.DataFrame) -> None:
    marks = ", ".join("?" * df.width)
    con.executemany(f"INSERT INTO {table} ({', '.join(df.columns)}) VALUES ({marks})", df.iter_rows())


def write(result: BatchResult, transactions: pl.DataFrame, articles: pl.DataFrame,
          customer_info: pl.DataFrame, path: Path = DB_PATH, demo: Sequence[int] = (),
          meta: dict[str, str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".db.tmp")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    try:
        con.executescript("PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;" + SCHEMA)
        personalized = pl.DataFrame({"customer_idx": result.active, "personalized": 1},
                                    schema={"customer_idx": pl.UInt32, "personalized": pl.Int8})
        demo_df = pl.DataFrame({"customer_idx": list(demo), "demo": 1},
                               schema={"customer_idx": pl.UInt32, "demo": pl.Int8})
        customers = (
            customer_info.select("customer_id", "customer_idx", "age",
                                 cg.age_bucket(pl.col("age")).alias("bucket"))
            .join(personalized, on="customer_idx", how="left").join(demo_df, on="customer_idx", how="left")
            .with_columns(pl.col("personalized", "demo").fill_null(0))
            .sort("customer_id")
        )
        _insert(con, "customers", customers)
        _insert(con, "articles", articles.select(ARTICLE_COLUMNS))
        _insert(con, "recommendations", result.personalized.sort("customer_idx", "rank"))
        _insert(con, "fallback", result.fallback)
        _insert(con, "purchases", recent_purchases(transactions)
                .with_columns(pl.col("t_dat").cast(pl.String)).select("customer_idx", "article_id", "t_dat")
                .sort("customer_idx", "article_id"))
        info = {"cutoff": str(result.cutoff), "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "personalized_customers": str(len(result.active)), **(meta or {})}
        _insert(con, "meta", pl.DataFrame({"key": list(info), "value": list(info.values())}))
        con.execute("CREATE INDEX customers_demo ON customers (demo) WHERE demo = 1")
        con.commit()
    finally:
        con.close()
    tmp.replace(path)
