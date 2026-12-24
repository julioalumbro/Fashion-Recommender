from datetime import date, timedelta

import pytest

from fashion_recommender import candidates as cg
from fashion_recommender import ranker

CUTOFF = date(2020, 9, 15)


@pytest.fixture
def config():
    return ranker.RankerConfig(
        train_weeks=1,
        negative_rate=0.5,
        candidates=cg.CandidateConfig({"repurchase": 5, "variants": 5, "bought_together": 5, "trending": 5}),
        lgb_params={"objective": "lambdarank", "n_estimators": 5, "min_child_samples": 1,
                    "min_data_in_bin": 1, "verbose": -1},
    )


def test_labels_mark_exactly_the_items_bought_that_week(tx, articles, customer_info, config):
    week = ranker.labeled_week(tx, CUTOFF, articles, customer_info, config, downsample=False, cache=False)
    positives = set(week.filter(week["label"] == 1).select("customer_idx", "article_id").iter_rows())
    # Bought on/after the cutoff: (1, 101) was a candidate (a repurchase). Customer 2's 300 and
    # customer 3's 999 were not proposed by any source: real misses, which candidate recall measures.
    assert positives == {(1, 101)}
    assert set(week.get_column("customer_idx").to_list()) == {1, 2, 3}   # only that week's buyers


def test_downsampling_keeps_every_positive_and_drops_lists_without_one(tx, articles, customer_info, config):
    full = ranker.labeled_week(tx, CUTOFF, articles, customer_info, config, downsample=False, cache=False)
    sampled = ranker.labeled_week(tx, CUTOFF, articles, customer_info, config, downsample=True, cache=False)
    assert sampled["label"].sum() == full["label"].sum()
    assert sampled.height < full.height
    assert set(sampled.get_column("customer_idx").to_list()) == {1}   # 2 and 3 had no hit


@pytest.fixture
def market():
    """Synthetic shop: 60 customers, 30 items, 4 weeks. Customers rebuy their favorites, so
    there is real signal for the ranker to learn."""
    import numpy as np
    import polars as pl

    rng = np.random.default_rng(0)
    start = date(2020, 8, 1)
    rows = []
    for cust in range(1, 61):
        favorites = rng.choice(30, size=3, replace=False) + 1000
        for _ in range(12):
            item = rng.choice(favorites) if rng.random() < 0.7 else rng.integers(1000, 1030)
            rows.append((start + timedelta(days=int(rng.integers(0, 28))), cust, int(item)))
    tx = pl.DataFrame({"t_dat": [r[0] for r in rows], "customer_idx": [r[1] for r in rows],
                       "article_id": [r[2] for r in rows], "price": [0.02] * len(rows),
                       "sales_channel_id": [1] * len(rows)},
                      schema={"t_dat": pl.Date, "customer_idx": pl.UInt32, "article_id": pl.Int32,
                              "price": pl.Float32, "sales_channel_id": pl.UInt8})
    ids = list(range(1000, 1030))
    articles = pl.DataFrame({"article_id": ids, "product_code": [i // 3 for i in ids]},
                            schema={"article_id": pl.Int32, "product_code": pl.Int32})
    from fashion_recommender.features import ARTICLE_CATEGORICALS
    articles = articles.with_columns([pl.Series(c, [f"{c}-{i % 3}" for i in ids]) for c in ARTICLE_CATEGORICALS])
    customers = pl.DataFrame({"customer_idx": list(range(1, 61)), "age": [20.0 + i % 40 for i in range(60)],
                              "FN": [0] * 60, "Active": [0] * 60, "club_member_status": ["ACTIVE"] * 60,
                              "fashion_news_frequency": ["NONE"] * 60},
                             schema={"customer_idx": pl.UInt32, "age": pl.Float32, "FN": pl.UInt8,
                                     "Active": pl.UInt8, "club_member_status": pl.String,
                                     "fashion_news_frequency": pl.String})
    return tx, articles, customers, start + timedelta(days=21)   # last week = validation


def test_train_and_recommend_end_to_end(market, config):
    tx, articles, customers, val_start = market
    train_df = ranker.build_training_set(tx, val_start, articles, customers, config, cache=False)
    assert train_df["label"].sum() > 0
    model = ranker.train(train_df, config)

    scored = ranker.labeled_week(tx, val_start, articles, customers, config, downsample=False, cache=False)
    recs = ranker.recommend(model, scored, k=3)
    assert recs and set(recs) <= set(scored.get_column("customer_idx").to_list())
    assert all(1 <= len(items) <= 3 and len(items) == len(set(items)) for items in recs.values())
