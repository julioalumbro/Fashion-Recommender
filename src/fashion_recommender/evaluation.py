"""Time-based train/validation split and ranking metrics.

The split never shuffles: the model only sees purchases strictly before the validation
week, exactly like predicting next week's purchases in production. A random split would
leak future behavior into training and overstate accuracy.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta

import polars as pl

from fashion_recommender.config import VALIDATION_DAYS, K

Predictions = Mapping[int, Sequence[int]]


@dataclass(frozen=True)
class Split:
    train: pl.DataFrame
    val_start: date
    # customer_idx -> set of article_ids bought during the validation window
    ground_truth: dict[int, set[int]]


def time_split(transactions: pl.DataFrame, val_start: date | None = None,
               days: int = VALIDATION_DAYS) -> Split:
    """Train on everything before ``val_start``; validate on the ``days`` days from it.

    Defaults to the last ``days`` days of the data.
    """
    if val_start is None:
        last_day = transactions.select(pl.col("t_dat").max()).item()
        val_start = last_day - timedelta(days=days - 1)
    val_end = val_start + timedelta(days=days)

    train = transactions.filter(pl.col("t_dat") < val_start)
    val = transactions.filter((pl.col("t_dat") >= val_start) & (pl.col("t_dat") < val_end))
    truth = (
        val.group_by("customer_idx")
        .agg(pl.col("article_id").unique())
        .iter_rows()
    )
    return Split(train=train, val_start=val_start,
                 ground_truth={cust: set(items) for cust, items in truth})


def average_precision_at_k(actual: set[int], predicted: Sequence[int], k: int = K) -> float:
    """AP@k: rewards correct items, and rewards them more the higher they are ranked."""
    if not actual:
        return 0.0
    hits = 0
    score = 0.0
    seen: set[int] = set()
    for rank, item in enumerate(predicted[:k], start=1):
        if item in actual and item not in seen:
            hits += 1
            score += hits / rank
        seen.add(item)
    return score / min(len(actual), k)


def map_at_k(ground_truth: Mapping[int, set[int]], predictions: Predictions, k: int = K) -> float:
    """Mean AP@k over customers who bought something in the window (the Kaggle definition).

    Customers we failed to predict for count as zero rather than being skipped.
    """
    if not ground_truth:
        return 0.0
    total = sum(average_precision_at_k(items, predictions.get(cust, ()), k)
                for cust, items in ground_truth.items())
    return total / len(ground_truth)


def recall_at_k(ground_truth: Mapping[int, set[int]], predictions: Predictions, k: int = K) -> float:
    """Share of all validation purchases that appear anywhere in the customer's top k.

    Used to judge candidate generation: the ranker can only reorder what candidates contain.
    """
    found = total = 0
    for cust, items in ground_truth.items():
        top = set(predictions.get(cust, ())[:k])
        found += len(items & top)
        total += len(items)
    return found / total if total else 0.0
