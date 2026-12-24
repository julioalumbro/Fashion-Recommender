"""Simple recommenders that every real model has to beat.

If the two-stage ranker can't clearly outperform these, it isn't earning its complexity.
"""

from collections.abc import Iterable
from datetime import timedelta

import polars as pl

from fashion_recommender.config import K


def popular_items(train: pl.DataFrame, days: int = 7, k: int = K) -> list[int]:
    """The k best-selling articles over the final ``days`` days of training data.

    Fashion is seasonal and trend-driven, so recent popularity beats all-time popularity.
    """
    last_day = train.select(pl.col("t_dat").max()).item()
    return (
        train.filter(pl.col("t_dat") > last_day - timedelta(days=days))
        .group_by("article_id")
        .len()
        .sort(["len", "article_id"], descending=[True, False])
        .head(k)
        .get_column("article_id")
        .to_list()
    )


def predict_popular(train: pl.DataFrame, customers: Iterable[int], k: int = K) -> dict[int, list[int]]:
    """Recommend the same trending items to everyone."""
    top = popular_items(train, k=k)
    return {cust: top for cust in customers}


def predict_repurchase(train: pl.DataFrame, customers: Iterable[int], weeks: int = 4,
                       k: int = K) -> dict[int, list[int]]:
    """Each customer's own recent purchases (most recent first), padded with trending items.

    People often rebuy basics or buy the same item in another size or color, which makes
    this surprisingly hard to beat.
    """
    customers = list(customers)
    last_day = train.select(pl.col("t_dat").max()).item()
    recent = (
        train.filter(
            (pl.col("t_dat") > last_day - timedelta(weeks=weeks))
            & pl.col("customer_idx").is_in(customers)
        )
        .group_by("customer_idx", "article_id")
        .agg(pl.col("t_dat").max().alias("last_bought"), pl.len().alias("times"))
        .sort(["customer_idx", "last_bought", "times", "article_id"],
              descending=[False, True, True, False])
        .group_by("customer_idx", maintain_order=True)
        .agg(pl.col("article_id").head(k))
    )
    own = dict(recent.iter_rows())
    popular = popular_items(train, k=k)

    predictions = {}
    for cust in customers:
        items = list(own.get(cust, []))
        for item in popular:
            if len(items) >= k:
                break
            if item not in items:
                items.append(item)
        predictions[cust] = items
    return predictions
