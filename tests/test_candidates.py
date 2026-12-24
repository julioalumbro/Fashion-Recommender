from datetime import date, timedelta

import pytest

from fashion_recommender import candidates as cg

CUTOFF = date(2020, 9, 15)   # matches the fixtures in conftest.py


def items_for(df, customer: int) -> list[int]:
    return df.filter(df["customer_idx"] == customer).get_column("article_id").to_list()


def test_repurchase_ranks_most_recent_first(tx):
    out = cg.repurchase(tx, CUTOFF, [1, 3], n=5)
    assert items_for(out, 1) == [100, 101]     # 100 last bought day 12, 101 day 10
    assert items_for(out, 3) == [300, 102]


def test_variants_suggest_other_active_colors_of_the_same_product(tx, articles):
    out = cg.same_product_variants(tx, CUTOFF, [1, 3], articles, n=5)
    assert items_for(out, 1) == [102]          # 100's sibling that sold recently
    assert items_for(out, 3) == [100]          # 102's sibling; 103 never sold, so it's skipped
    assert 103 not in out.get_column("article_id").to_list()


def test_bought_together_uses_shared_baskets(tx):
    out = cg.bought_together(tx, CUTOFF, [1, 2, 3], n=5, min_count=2)
    # 100 <-> 101 were bought together in 2 baskets, so each recommends the other.
    assert set(items_for(out, 1)) == {100, 101}
    assert set(items_for(out, 2)) == {100, 101}
    assert items_for(out, 3) == []             # 102/300 pair seen only once: below min_count


def test_trending_differs_by_age_bucket(tx, customer_info):
    out = cg.trending_by_age(tx, CUTOFF, [1, 3, 4, 77], customer_info, n=3, days=7)
    assert items_for(out, 1) == [100, 101]     # young buyers' week: 100 x3, 101 x2
    assert items_for(out, 3) == [300, 102]     # older buyer's week
    assert items_for(out, 4) == items_for(out, 77)   # unknown age and unknown customer share a list


def test_combine_unions_sources_and_keeps_per_source_ranks():
    import polars as pl

    schema = cg.CANDIDATE_SCHEMA
    a = pl.DataFrame({"customer_idx": [1, 1], "article_id": [10, 11], "score": [0.9, 0.5]}, schema=schema)
    b = pl.DataFrame({"customer_idx": [1], "article_id": [11], "score": [7.0]}, schema=schema)
    out = cg.combine({"a": a, "b": b}).sort("article_id")
    assert out.get_column("article_id").to_list() == [10, 11]
    assert out.get_column("a_rank").to_list() == [1, 2]
    assert out.get_column("b_rank").to_list() == [None, 1]
    assert out.get_column("n_sources").to_list() == [1, 2]


def test_candidate_recall_and_oracle():
    import polars as pl

    truth = {1: {10, 20}, 2: {30}}
    cands = pl.DataFrame({"customer_idx": [1, 1, 2], "article_id": [10, 99, 98]},
                         schema={"customer_idx": pl.UInt32, "article_id": pl.Int32})
    assert cg.candidate_recall(cg.ground_truth_frame(truth), cands) == pytest.approx(1 / 3)
    # Customer 1: perfect ranker puts 10 first -> AP = 1/2. Customer 2: nothing to find -> 0.
    assert cg.oracle_map(truth, cands) == pytest.approx(0.25)


def test_no_leakage_rows_on_or_after_cutoff_never_change_candidates(tx, articles, customer_info):
    """The guard that matters most: rewrite the future, and stage 1 must not notice."""
    import polars as pl

    config = cg.CandidateConfig({"repurchase": 5, "variants": 5, "bought_together": 5,
                                 "trending": 5})
    customers = [1, 2, 3, 4]

    def run(transactions):
        return cg.generate(transactions, CUTOFF, customers, articles, customer_info, config) \
            .sort(["customer_idx", "article_id"])

    baseline = run(tx)

    future = pl.DataFrame({
        "t_dat": [CUTOFF + timedelta(days=d % 7) for d in range(50)],
        "customer_idx": [1 + d % 4 for d in range(50)],
        "article_id": [999] * 50,                       # a massive future trend
        "price": [0.09] * 50,
        "sales_channel_id": [2] * 50,
    }, schema=tx.schema)
    rewritten = pl.concat([tx.filter(pl.col("t_dat") < CUTOFF), future])

    assert run(rewritten).equals(baseline)
    assert 999 not in baseline.get_column("article_id").to_list()
