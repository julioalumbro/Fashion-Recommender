from datetime import timedelta

import pytest

from fashion_recommender import batch, ranker
from fashion_recommender import candidates as cg
from fashion_recommender.config import K


@pytest.fixture
def config():
    return ranker.RankerConfig(
        train_weeks=2,
        candidates=cg.CandidateConfig({"repurchase": 5, "variants": 5, "bought_together": 5, "trending": 5}),
        lgb_params={"objective": "lambdarank", "n_estimators": 5, "min_child_samples": 1,
                    "min_data_in_bin": 1, "verbose": -1},
    )


@pytest.fixture
def shop(market):
    """The synthetic market plus a lapsed customer (last bought ~a year ago) and one who never bought."""
    import polars as pl

    tx, articles, customers, _ = market
    first_day = tx.get_column("t_dat").min()
    lapsed = pl.DataFrame({"t_dat": [first_day - timedelta(days=300)], "customer_idx": [61], "article_id": [1000],
                           "price": [0.02], "sales_channel_id": [1]}, schema=tx.schema)
    tx = pl.concat([lapsed, tx])
    extra = pl.DataFrame({"customer_idx": [61, 62], "age": [30.0, None], "FN": [0, 0], "Active": [0, 0],
                          "club_member_status": ["ACTIVE", None], "fashion_news_frequency": ["NONE", None]},
                         schema=customers.schema)
    customers = pl.concat([customers, extra]).with_columns(
        pl.format("cust{}", pl.col("customer_idx")).alias("customer_id"))
    # Display-only catalog text the serving database stores.
    articles = articles.with_columns([pl.format(f"{c}-{{}}", pl.col("article_id")).alias(c)
                                      for c in batch.ARTICLE_COLUMNS if c not in articles.columns])
    return tx, articles, customers


@pytest.fixture
def result(shop, config):
    tx, articles, customers = shop
    return batch.run(tx, articles, customers, config, chunk_size=25, cache=False, log=lambda _: None)


def test_predicts_the_week_after_the_data_ends(shop, result):
    tx, _, _ = shop
    assert result.cutoff == tx.get_column("t_dat").max() + timedelta(days=1)


def test_only_recently_active_customers_are_ranked(result):
    assert result.active == list(range(1, 61))   # 61 is lapsed, 62 never bought
    assert set(result.personalized.get_column("customer_idx").unique().to_list()) == set(range(1, 61))


def test_every_ranked_customer_gets_k_distinct_items_in_rank_order(result):
    per_customer = result.personalized.group_by("customer_idx").agg("rank", "article_id")
    for ranks, items in per_customer.select("rank", "article_id").iter_rows():
        assert sorted(ranks) == list(range(1, K + 1))
        assert len(set(items)) == K


def test_chunking_does_not_change_the_results(shop, config):
    tx, articles, customers = shop
    model = ranker.train(ranker.build_training_set(tx, batch.next_week_start(tx), articles, customers, config,
                                                   cache=False), config)
    small = batch.run(tx, articles, customers, config, chunk_size=7, model=model, log=lambda _: None)
    whole = batch.run(tx, articles, customers, config, chunk_size=1_000, model=model, log=lambda _: None)
    cols = ["customer_idx", "rank", "article_id"]
    assert small.personalized.select(cols).sort(cols).equals(whole.personalized.select(cols).sort(cols))


def test_top_up_fills_short_lists_from_trending_without_duplicates(shop):
    import polars as pl

    tx, _, customers = shop
    cutoff = batch.next_week_start(tx)
    fallback = batch.fallback_lists(tx, cutoff, customers)
    short = pl.DataFrame({"customer_idx": [1, 1], "rank": [1, 2], "article_id": [1000, 1001],
                          "score": [2.0, 1.0], "reason": ["repurchase", "repurchase"]},
                         schema={"customer_idx": pl.UInt32, "rank": pl.UInt8, "article_id": pl.Int32,
                                 "score": pl.Float32, "reason": pl.String})
    filled = batch.top_up(short, [1, 2], customers, fallback)
    one = filled.filter(pl.col("customer_idx") == 1).sort("rank")
    assert one.get_column("article_id").head(2).to_list() == [1000, 1001]   # the model's picks stay first
    assert one.height == K and one.get_column("article_id").n_unique() == K
    assert filled.filter(pl.col("customer_idx") == 2).height == K           # no candidates at all


def test_fallback_lists_cover_each_age_bucket_and_overall(shop):
    tx, _, customers = shop
    fallback = batch.fallback_lists(tx, batch.next_week_start(tx), customers)
    assert "all" in fallback.get_column("bucket").to_list()
    assert fallback.group_by("bucket").len().get_column("len").max() <= K


def test_written_database_serves_ranked_and_fallback_customers(shop, result, tmp_path):
    from fashion_recommender.api import Store

    tx, articles, customers = shop
    db = tmp_path / "recs.db"
    batch.write(result, tx, articles, customers, path=db, demo=[1, 2])
    store = Store(db)

    ranked = store.customer("cust1")
    assert ranked["personalized"] and len(ranked["recommendations"]) == K
    assert [r["article_id"] for r in ranked["recommendations"]] == \
        result.personalized.filter(result.personalized["customer_idx"] == 1).sort("rank")["article_id"].to_list()
    assert ranked["recent_purchases"]

    lapsed = store.customer("cust61")
    assert not lapsed["personalized"]
    assert lapsed["recommendations"] and all(r["reason"] == "trending" for r in lapsed["recommendations"])
    assert store.customer("cust62")["recommendations"]   # unknown age -> 'unknown' or overall list
    assert store.customer("nobody") is None
    assert store.demo_customers() == ["cust1", "cust2"]
    assert store.meta()["cutoff"] == str(result.cutoff)
    assert not db.with_suffix(".db.tmp").exists()
