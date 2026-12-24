"""Stage 1: candidate generation.

Each source proposes a short list of items per customer from a different signal. The union
(about 100 items per customer) goes to the stage-2 ranker, which can only reorder what is
here, so candidate *recall* caps the whole system's accuracy.

Leakage guard: every function takes the full transaction table plus an explicit ``cutoff``
and only looks at rows strictly before it. Nothing on or after the cutoff (the week being
predicted) can reach a candidate or its score; ``tests/test_candidates.py`` checks this.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import polars as pl
import scipy.sparse as sp

CANDIDATE_SCHEMA = {"customer_idx": pl.UInt32, "article_id": pl.Int32, "score": pl.Float32}


def history(transactions: pl.DataFrame, cutoff: date, days: int | None = None) -> pl.DataFrame:
    """Purchases strictly before ``cutoff``, optionally only the final ``days`` days."""
    rows = transactions.filter(pl.col("t_dat") < cutoff)
    if days is not None:
        rows = rows.filter(pl.col("t_dat") >= cutoff - timedelta(days=days))
    return rows


def _top_n_per_customer(df: pl.DataFrame, n: int) -> pl.DataFrame:
    """Keep each customer's ``n`` highest-scoring items (ties broken by article id)."""
    return (
        df.sort(["customer_idx", "score", "article_id"], descending=[False, True, False])
        .group_by("customer_idx", maintain_order=True)
        .head(n)
        .select(pl.col("customer_idx").cast(pl.UInt32), pl.col("article_id").cast(pl.Int32),
                pl.col("score").cast(pl.Float32))
    )


def _recent_items(transactions: pl.DataFrame, cutoff: date, customers: Sequence[int],
                  days: int, per_customer: int) -> pl.DataFrame:
    """Each customer's most recently bought distinct items: the seeds for item-to-item sources."""
    return (
        history(transactions, cutoff, days)
        .filter(pl.col("customer_idx").is_in(customers))
        .group_by("customer_idx", "article_id")
        .agg(pl.col("t_dat").max().alias("last_bought"))
        .sort(["customer_idx", "last_bought", "article_id"], descending=[False, True, False])
        .group_by("customer_idx", maintain_order=True)
        .head(per_customer)
    )


def _item_popularity(transactions: pl.DataFrame, cutoff: date, days: int) -> pl.DataFrame:
    """Sales count per article over the final ``days`` before the cutoff."""
    return history(transactions, cutoff, days).group_by("article_id").agg(pl.len().alias("sales"))


# --------------------------------------------------------------------------- sources


def repurchase(transactions: pl.DataFrame, cutoff: date, customers: Sequence[int],
               n: int = 30, days: int = 182) -> pl.DataFrame:
    """Items the customer already bought, most recent first. Score = 1 / (days since + 1)."""
    rows = (
        history(transactions, cutoff, days)
        .filter(pl.col("customer_idx").is_in(customers))
        .group_by("customer_idx", "article_id")
        .agg(pl.col("t_dat").max().alias("last_bought"))
        .with_columns(score=1.0 / ((pl.lit(cutoff) - pl.col("last_bought")).dt.total_days() + 1))
    )
    return _top_n_per_customer(rows, n)


def same_product_variants(transactions: pl.DataFrame, cutoff: date, customers: Sequence[int],
                          articles: pl.DataFrame, n: int = 15, seed_days: int = 84,
                          active_days: int = 28) -> pl.DataFrame:
    """Other colors/versions of products the customer bought (articles sharing a product_code).

    Only variants that sold in the last ``active_days`` are proposed: an item nobody has
    bought for a month is likely out of stock. Score = recent sales of the variant.
    """
    seeds = _recent_items(transactions, cutoff, customers, seed_days, per_customer=20)
    codes = articles.select("article_id", "product_code")
    active = _item_popularity(transactions, cutoff, active_days)
    rows = (
        seeds.join(codes, on="article_id")
        .select("customer_idx", "product_code", pl.col("article_id").alias("seed_id"))
        .join(codes, on="product_code")
        .filter(pl.col("article_id") != pl.col("seed_id"))
        .join(active, on="article_id")
        .group_by("customer_idx", "article_id")
        .agg(pl.col("sales").first().cast(pl.Float32).alias("score"))
    )
    return _top_n_per_customer(rows, n)


def bought_together(transactions: pl.DataFrame, cutoff: date, customers: Sequence[int],
                    n: int = 20, pair_days: int = 28, seed_days: int = 84,
                    neighbors: int = 10, min_count: int = 2) -> pl.DataFrame:
    """'Customers who bought A also bought B': items co-purchased with the customer's items.

    Pairs come from same-customer, same-day baskets in the last ``pair_days`` before the
    cutoff. Strength of A -> B is P(B | A) = baskets with both / baskets with A.
    A customer's score for B sums P(B | A) over their recent items A.
    """
    baskets = history(transactions, cutoff, pair_days).select("customer_idx", "t_dat", "article_id").unique()
    item_baskets = baskets.group_by("article_id").agg(pl.len().alias("baskets_a"))
    pairs = (
        baskets.join(baskets, on=["customer_idx", "t_dat"], suffix="_b")
        .filter(pl.col("article_id") != pl.col("article_id_b"))
        .group_by("article_id", "article_id_b")
        .agg(pl.len().alias("together"))
        .filter(pl.col("together") >= min_count)
        .join(item_baskets, on="article_id")
        .with_columns(strength=pl.col("together") / pl.col("baskets_a"))
        .sort(["article_id", "strength", "article_id_b"], descending=[False, True, False])
        .group_by("article_id", maintain_order=True)
        .head(neighbors)
    )
    seeds = _recent_items(transactions, cutoff, customers, seed_days, per_customer=20)
    rows = (
        seeds.join(pairs, on="article_id")
        .group_by("customer_idx", pl.col("article_id_b").alias("article_id"))
        .agg(pl.col("strength").sum().alias("score"))
    )
    return _top_n_per_customer(rows, n)


def age_bucket(age: pl.Expr) -> pl.Expr:
    """<=24, 25-34, 35-44, 45-54, 55+, or 'unknown' when age is missing."""
    return (
        pl.when(age.is_null()).then(pl.lit("unknown"))
        .when(age <= 24).then(pl.lit("<=24"))
        .when(age <= 34).then(pl.lit("25-34"))
        .when(age <= 44).then(pl.lit("35-44"))
        .when(age <= 54).then(pl.lit("45-54"))
        .otherwise(pl.lit("55+"))
    )


def trending_by_age(transactions: pl.DataFrame, cutoff: date, customers: Sequence[int],
                    customer_info: pl.DataFrame, n: int = 30, days: int = 7) -> pl.DataFrame:
    """Best-sellers of the final week among customers in the same age bucket.

    The only source that covers brand-new and lapsed customers. Score = bucket sales count.
    """
    ages = customer_info.select("customer_idx", age_bucket(pl.col("age")).alias("bucket"))
    top = (
        history(transactions, cutoff, days)
        .join(ages, on="customer_idx")
        .group_by("bucket", "article_id")
        .agg(pl.len().cast(pl.Float32).alias("score"))
        .sort(["bucket", "score", "article_id"], descending=[False, True, False])
        .group_by("bucket", maintain_order=True)
        .head(n)
    )
    targets = ages.filter(pl.col("customer_idx").is_in(customers))
    # Customers missing from the customer table get the overall-unknown bucket's list.
    missing = pl.DataFrame({"customer_idx": customers}, schema={"customer_idx": pl.UInt32}) \
        .join(targets, on="customer_idx", how="anti").with_columns(bucket=pl.lit("unknown"))
    rows = pl.concat([targets, missing]).join(top, on="bucket")
    return _top_n_per_customer(rows, n)


def collaborative_filtering(transactions: pl.DataFrame, cutoff: date, customers: Sequence[int],
                            n: int = 20, days: int = 84, factors: int = 64, iterations: int = 15,
                            regularization: float = 0.05, seed: int = 42) -> pl.DataFrame:
    """'Shoppers like you bought': implicit-feedback ALS matrix factorization.

    Trained only on the final ``days`` before the cutoff (fashion taste drifts quickly).
    Customers with no purchases in that window get no ALS candidates.
    """
    from implicit.als import AlternatingLeastSquares

    window = history(transactions, cutoff, days)
    counts = window.group_by("customer_idx", "article_id").agg(pl.len().alias("count"))
    # implicit needs dense 0..n-1 row/column ids, so map customers and articles onto them.
    item_index = counts.select(pl.col("article_id").unique().sort()).with_row_index("item_idx")
    user_index = counts.select(pl.col("customer_idx").unique().sort()).with_row_index("user_idx")
    item_ids, user_ids = item_index.get_column("article_id"), user_index.get_column("customer_idx")
    coo = counts.join(item_index, on="article_id").join(user_index, on="customer_idx")
    matrix = sp.csr_matrix(
        (np.log1p(coo.get_column("count").to_numpy()).astype(np.float32),
         (coo.get_column("user_idx").to_numpy(), coo.get_column("item_idx").to_numpy())),
        shape=(len(user_ids), len(item_ids)),
    )

    model = AlternatingLeastSquares(factors=factors, iterations=iterations,
                                    regularization=regularization, random_state=seed)
    model.fit(matrix, show_progress=False)

    targets = user_index.filter(pl.col("customer_idx").is_in(customers))
    if targets.is_empty():
        return pl.DataFrame(schema=CANDIDATE_SCHEMA)
    user_rows = targets.get_column("user_idx").to_numpy()
    ids, scores = model.recommend(user_rows, matrix[user_rows], N=n, filter_already_liked_items=False)
    k = ids.shape[1]
    rows = pl.DataFrame({
        "customer_idx": np.repeat(targets.get_column("customer_idx").to_numpy(), k),
        "item_idx": ids.ravel().astype(np.uint32),   # matches with_row_index's UInt32
        "score": scores.ravel().astype(np.float32),
    }).join(item_index, on="item_idx").drop("item_idx")
    return _top_n_per_customer(rows, n)


# --------------------------------------------------------------------------- combining


@dataclass(frozen=True)
class CandidateConfig:
    """How many candidates each source may contribute per customer (~100 after de-duplication)."""

    quotas: dict[str, int] = field(default_factory=lambda: {
        "repurchase": 30, "variants": 15, "bought_together": 20, "trending": 30, "als": 20,
    })

    def scaled(self, factor: float) -> "CandidateConfig":
        return CandidateConfig({name: max(1, round(q * factor)) for name, q in self.quotas.items()})


Source = Callable[[int], pl.DataFrame]   # quota -> candidates


def sources(transactions: pl.DataFrame, cutoff: date, customers: Sequence[int],
            articles: pl.DataFrame, customer_info: pl.DataFrame) -> dict[str, Source]:
    """Every source, bound to one cutoff and customer list, keyed by name."""
    return {
        "repurchase": lambda n: repurchase(transactions, cutoff, customers, n=n),
        "variants": lambda n: same_product_variants(transactions, cutoff, customers, articles, n=n),
        "bought_together": lambda n: bought_together(transactions, cutoff, customers, n=n),
        "trending": lambda n: trending_by_age(transactions, cutoff, customers, customer_info, n=n),
        "als": lambda n: collaborative_filtering(transactions, cutoff, customers, n=n),
    }


def combine(per_source: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Union of all sources, one row per (customer, item).

    Keeps each source's score and within-source rank as columns (null when that source did
    not propose the item). The ranker uses them as features: "repurchase rank 1" and
    "trending rank 25" mean very different things.
    """
    wide = None
    for name, df in per_source.items():
        df = df.with_columns(
            pl.col("score").rank("ordinal", descending=True).over("customer_idx").cast(pl.UInt16)
            .alias(f"{name}_rank")
        ).rename({"score": f"{name}_score"})
        wide = df if wide is None else wide.join(df, on=["customer_idx", "article_id"], how="full",
                                                 coalesce=True)
    if wide is None:
        return pl.DataFrame(schema={"customer_idx": pl.UInt32, "article_id": pl.Int32})
    return wide.with_columns(
        pl.sum_horizontal([pl.col(f"{n}_rank").is_not_null() for n in per_source]).cast(pl.UInt8)
        .alias("n_sources")
    )


def generate(transactions: pl.DataFrame, cutoff: date, customers: Sequence[int], articles: pl.DataFrame,
             customer_info: pl.DataFrame, config: CandidateConfig = CandidateConfig()) -> pl.DataFrame:
    srcs = sources(transactions, cutoff, customers, articles, customer_info)
    return combine({name: srcs[name](quota) for name, quota in config.quotas.items()})


# --------------------------------------------------------------------------- measuring


def ground_truth_frame(ground_truth: dict[int, set[int]]) -> pl.DataFrame:
    pairs = [(c, a) for c, items in ground_truth.items() for a in items]
    return pl.DataFrame(pairs, schema={"customer_idx": pl.UInt32, "article_id": pl.Int32}, orient="row")


def candidate_recall(truth: pl.DataFrame, candidates: pl.DataFrame) -> float:
    """Share of the week's actual (customer, item) purchases present among the candidates."""
    found = truth.join(candidates.select("customer_idx", "article_id").unique(),
                       on=["customer_idx", "article_id"], how="semi").height
    return found / truth.height if truth.height else 0.0


def oracle_map(ground_truth: dict[int, set[int]], candidates: pl.DataFrame, k: int = 12) -> float:
    """MAP@k a *perfect* ranker would reach with these candidates: the stage-2 ceiling."""
    from fashion_recommender.evaluation import map_at_k

    proposed = dict(candidates.group_by("customer_idx").agg(pl.col("article_id")).iter_rows())
    predictions = {}
    for cust, items in ground_truth.items():
        hits = [a for a in proposed.get(cust, ()) if a in items]
        predictions[cust] = hits[:k]
    return map_at_k(ground_truth, predictions, k)
