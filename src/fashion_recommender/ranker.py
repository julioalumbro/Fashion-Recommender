"""Stage 2: a LightGBM LambdaRank model that reorders each customer's candidates.

Training data comes from the weeks *before* the validation week. For each training week:
generate candidates at the week's start, compute features from data before it, and label
which candidates the customer actually bought that week. Bought candidates are always
kept; unbought ones are downsampled, since about 99% of candidates are never bought.
"""

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from fashion_recommender import candidates as cg
from fashion_recommender import features as ft
from fashion_recommender.config import PROCESSED_DIR, PROJECT_ROOT, K
from fashion_recommender.evaluation import time_split

CACHE_DIR = PROCESSED_DIR / "cache"
# Written by `fashion-recommender tune`; committed so the tuned model is reproducible.
TUNED_PARAMS = PROJECT_ROOT / "configs" / "ranker_params.json"


@dataclass(frozen=True)
class RankerConfig:
    train_weeks: int = 4
    negative_rate: float = 0.2            # share of unbought candidates kept for training
    seed: int = 42
    use_categoricals: bool = True          # treat catalog codes as categories (vs. plain numbers)
    candidates: cg.CandidateConfig = field(default_factory=cg.CandidateConfig)
    lgb_params: dict = field(default_factory=lambda: {
        "objective": "lambdarank",
        "learning_rate": 0.05,
        "n_estimators": 300,
        "num_leaves": 63,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "verbose": -1,
    })

    @classmethod
    def tuned(cls, path: Path = TUNED_PARAMS) -> "RankerConfig":
        """Defaults overridden by the tuned settings, if tuning has been run."""
        config = cls()
        if not path.exists():
            return config
        saved = json.loads(path.read_text())
        return replace(config, negative_rate=saved["negative_rate"],
                       use_categoricals=saved["use_categoricals"],
                       lgb_params={**config.lgb_params, **saved["lgb_params"]})


def week_truth(transactions: pl.DataFrame, start: date) -> pl.DataFrame:
    """(customer, article) pairs bought in the 7 days from ``start``."""
    return (
        transactions.filter((pl.col("t_dat") >= start) & (pl.col("t_dat") < start + timedelta(days=7)))
        .select("customer_idx", "article_id").unique()
    )


def week_candidates(transactions: pl.DataFrame, cutoff: date, customers: Sequence[int],
                    articles: pl.DataFrame, customer_info: pl.DataFrame,
                    config: cg.CandidateConfig, cache: bool = True) -> pl.DataFrame:
    """Candidates for one cutoff, cached on disk so repeated experiments skip rebuilding them.

    The cache key includes the cutoff, the quotas and the customer set, so a stale file
    can't be reused for a different experiment.
    """
    key = "_".join(f"{k}{v}" for k, v in sorted(config.quotas.items()))
    path = CACHE_DIR / f"candidates_{cutoff}_{key}_{len(customers)}.parquet"
    if cache and path.exists():
        return pl.read_parquet(path)
    df = cg.generate(transactions, cutoff, customers, articles, customer_info, config)
    if cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(path)
    return df


def labeled_candidates(transactions: pl.DataFrame, cutoff: date, articles: pl.DataFrame,
                       customer_info: pl.DataFrame, config: cg.CandidateConfig,
                       cache: bool = True) -> pl.DataFrame:
    """Every candidate of the customers who bought in the week from ``cutoff``, with a 0/1 label."""
    truth = week_truth(transactions, cutoff)
    customers = truth.get_column("customer_idx").unique().sort().to_list()
    cands = week_candidates(transactions, cutoff, customers, articles, customer_info, config, cache)
    return cands.join(truth.with_columns(pl.lit(1, pl.Int8).alias("label")),
                      on=["customer_idx", "article_id"], how="left") \
        .with_columns(pl.col("label").fill_null(0))


def only_lists_with_a_hit(df: pl.DataFrame) -> pl.DataFrame:
    """LambdaRank learns from comparisons inside a customer's list: a list with no purchase
    in it teaches nothing, so training drops those customers."""
    return df.filter(pl.col("label").max().over("customer_idx") == 1)


def downsample_negatives(df: pl.DataFrame, rate: float, seed: int) -> pl.DataFrame:
    """Keep every positive and a random ``rate`` share of negatives."""
    rng = np.random.default_rng(seed)
    keep = (df.get_column("label").to_numpy() == 1) | (rng.random(df.height) < rate)
    return only_lists_with_a_hit(df.filter(pl.Series(keep)))


def labeled_week(transactions: pl.DataFrame, cutoff: date, articles: pl.DataFrame,
                 customer_info: pl.DataFrame, config: RankerConfig, *, downsample: bool,
                 cache: bool = True) -> pl.DataFrame:
    """Features + label for one week's candidates (downsampled for training, complete for scoring)."""
    labeled = labeled_candidates(transactions, cutoff, articles, customer_info, config.candidates, cache)
    if downsample:
        labeled = downsample_negatives(labeled, config.negative_rate, config.seed + cutoff.toordinal())
    return ft.build(transactions, cutoff, labeled, articles, customer_info)


def with_group(week: pl.DataFrame, week_number: int) -> pl.DataFrame:
    """One ranking group per (week, customer): the same customer in two weeks is two lists."""
    return week.with_columns((pl.lit(week_number, pl.UInt64) * 10_000_000 + pl.col("customer_idx"))
                             .alias("group"))


def build_training_set(transactions: pl.DataFrame, val_start: date, articles: pl.DataFrame,
                       customer_info: pl.DataFrame, config: RankerConfig, cache: bool = True) -> pl.DataFrame:
    weeks = []
    for w in range(1, config.train_weeks + 1):
        cutoff = val_start - timedelta(days=7 * w)
        t = time.perf_counter()
        week = labeled_week(transactions, cutoff, articles, customer_info, config, downsample=True, cache=cache)
        print(f"  week from {cutoff}: {week.height:,} rows, {int(week['label'].sum()):,} positives "
              f"({time.perf_counter() - t:.0f}s)")
        weeks.append(with_group(week, w))
    return pl.concat(weeks, how="diagonal_relaxed").sort("group")


def _matrix(df: pl.DataFrame, columns: Sequence[str]) -> np.ndarray:
    return df.select([pl.col(c).cast(pl.Float32) for c in columns]).to_numpy()


def train(train_df: pl.DataFrame, config: RankerConfig, exclude: Sequence[str] = ()) -> lgb.LGBMRanker:
    if train_df.is_empty():
        raise ValueError("No training rows: do the training weeks have purchase history before them?")
    columns = [c for c in ft.feature_columns(train_df) if c not in exclude]
    group_sizes = train_df.group_by("group", maintain_order=True).len().get_column("len").to_numpy()
    categorical = [c for c in ft.CATEGORICAL_FEATURES if c in columns] if config.use_categoricals else []
    model = lgb.LGBMRanker(random_state=config.seed, **config.lgb_params)
    model.fit(_matrix(train_df, columns), train_df.get_column("label").to_numpy(), group=group_sizes,
              feature_name=list(columns), categorical_feature=categorical)
    return model


def recommend(model: lgb.LGBMRanker, scored: pl.DataFrame, k: int = K) -> dict[int, list[int]]:
    """Each customer's top-k candidates by model score."""
    columns = model.feature_name_
    scores = model.booster_.predict(_matrix(scored, columns))
    top = (
        scored.select("customer_idx", "article_id").with_columns(pl.Series("score", scores))
        .sort(["customer_idx", "score"], descending=[False, True])
        .group_by("customer_idx", maintain_order=True)
        .agg(pl.col("article_id").head(k))
    )
    return dict(top.iter_rows())


def save(model: lgb.LGBMRanker, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(path))


def validation_frame(transactions: pl.DataFrame, articles: pl.DataFrame, customer_info: pl.DataFrame,
                     config: RankerConfig, cache: bool = True):
    """Every candidate (no downsampling) for the held-out week, plus its ground truth."""
    split = time_split(transactions)
    customers = sorted(split.ground_truth)
    cands = week_candidates(transactions, split.val_start, customers, articles, customer_info,
                            config.candidates, cache)
    return split, ft.build(transactions, split.val_start, cands, articles, customer_info)
