from datetime import date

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


def test_train_and_recommend_end_to_end(market, config):
    tx, articles, customers, val_start = market
    train_df = ranker.build_training_set(tx, val_start, articles, customers, config, cache=False)
    assert train_df["label"].sum() > 0
    model = ranker.train(train_df, config)

    scored = ranker.labeled_week(tx, val_start, articles, customers, config, downsample=False, cache=False)
    recs = ranker.recommend(model, scored, k=3)
    assert recs and set(recs) <= set(scored.get_column("customer_idx").to_list())
    assert all(1 <= len(items) <= 3 and len(items) == len(set(items)) for items in recs.values())
