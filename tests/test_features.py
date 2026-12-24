from datetime import date, timedelta

import pytest

from fashion_recommender import candidates as cg
from fashion_recommender import features as ft

CUTOFF = date(2020, 9, 15)


@pytest.fixture
def candidates(tx, articles, customer_info):
    config = cg.CandidateConfig({"repurchase": 5, "variants": 5, "bought_together": 5, "trending": 5})
    return cg.generate(tx, CUTOFF, [1, 2, 3, 4], articles, customer_info, config)


def row(df, customer: int, article: int) -> dict:
    hit = df.filter((df["customer_idx"] == customer) & (df["article_id"] == article))
    assert hit.height == 1, f"expected one row for ({customer}, {article})"
    return hit.row(0, named=True)


def test_item_momentum_and_newness(tx, customer_info):
    items = ft.item_features(tx, CUTOFF, customer_info)
    r = row(items.with_columns(customer_idx=0), 0, 300)
    assert r["item_sales_1d"] == 1          # day 14
    assert r["item_sales_7d"] == 2          # days 13 and 14
    assert r["item_age_days"] == 2          # first sold day 13, cutoff day 15
    assert r["item_days_since_sale"] == 1


def test_customer_activity(tx):
    cust = ft.customer_features(tx, CUTOFF, [1, 2])
    r = cust.filter(cust["customer_idx"] == 1).row(0, named=True)
    assert r["cust_purchases_all"] == 3     # the day-15 purchase is on the cutoff: excluded
    assert r["cust_days_since_last"] == 3
    assert r["cust_online_share"] == 1.0


def test_customer_item_history(tx, articles, customer_info, candidates):
    built = ft.build(tx, CUTOFF, candidates, articles, customer_info)
    r = row(built, 1, 100)
    assert r["ci_times_bought"] == 2
    assert r["ci_days_since_bought"] == 3
    assert r["ci_product_times_bought"] == 2          # product 1 = articles 100/102/103
    assert r["ci_index_group_share"] > 0


def test_no_leakage_rows_on_or_after_cutoff_never_change_features(tx, articles, customer_info, candidates):
    import polars as pl

    baseline = ft.build(tx, CUTOFF, candidates, articles, customer_info).sort(["customer_idx", "article_id"])

    future = pl.DataFrame({
        "t_dat": [CUTOFF + timedelta(days=d % 7) for d in range(40)],
        "customer_idx": [1 + d % 4 for d in range(40)],
        "article_id": [100, 300] * 20,
        "price": [9.99] * 40,
        "sales_channel_id": [2] * 40,
    }, schema=tx.schema)
    rewritten = pl.concat([tx.filter(pl.col("t_dat") < CUTOFF), future])
    again = ft.build(rewritten, CUTOFF, candidates, articles, customer_info).sort(["customer_idx", "article_id"])

    assert again.equals(baseline)


def test_feature_columns_exclude_ids_and_label(tx, articles, customer_info, candidates):
    built = ft.build(tx, CUTOFF, candidates, articles, customer_info)
    cols = ft.feature_columns(built.with_columns(label=0))
    assert "customer_idx" not in cols and "article_id" not in cols and "label" not in cols
    assert {"repurchase_rank", "item_trend", "ci_times_bought", "price_vs_usual"} <= set(cols)
