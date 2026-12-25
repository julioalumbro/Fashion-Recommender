from datetime import date

import pytest

import fashion_recommender  # noqa: F401  (sets environment flags; must load before polars)

# Polars is imported inside each fixture so the package's environment setup runs first.


@pytest.fixture
def transactions():
    """Three weeks of tiny, hand-checkable purchase history (baseline + evaluation tests).

    Days 1-14 are training data; days 15-21 are the validation week.
    """
    import polars as pl

    rows = [
        # (day, customer, article)
        (1, 1, 100), (2, 1, 101), (10, 1, 102),
        (3, 2, 200), (12, 2, 200), (13, 2, 201),
        (11, 3, 300), (12, 3, 300), (13, 3, 300), (14, 4, 300),   # 300 trends in week 2
        (14, 4, 301), (14, 5, 301),
        # validation week
        (15, 1, 102), (16, 1, 300),
        (17, 2, 999),
        (20, 3, 300), (21, 3, 301),
    ]
    return pl.DataFrame(
        {
            "t_dat": [date(2020, 9, d) for d, _, _ in rows],
            "customer_idx": [c for _, c, _ in rows],
            "article_id": [a for _, _, a in rows],
        },
        schema={"t_dat": pl.Date, "customer_idx": pl.UInt32, "article_id": pl.Int32},
    )


@pytest.fixture
def tx():
    """Small history for candidate, feature and ranker tests. The cutoff is 2020-09-15.

    Includes price and sales channel so features can be computed.
    """
    import polars as pl

    rows = [
        # (day, customer, article, price, channel)
        # customer 1 (age 22): bought 100 and 101 together on day 10; 100 again on day 12
        (10, 1, 100, 0.03, 2), (10, 1, 101, 0.02, 2), (12, 1, 100, 0.03, 2),
        # customer 2 (age 23): same pair 100+101 on day 11, so 100 -> 101 has count 2
        (11, 2, 100, 0.03, 1), (11, 2, 101, 0.02, 1),
        # customer 3 (age 60): bought 102 (same product as 100) and 300
        (13, 3, 102, 0.05, 1), (13, 3, 300, 0.01, 1), (14, 3, 300, 0.01, 1),
        # customer 4 (age unknown) last shopped two weeks before the cutoff.
        # Article 103 is a variant of 100 that never sells, so it should never be proposed.
        (1, 4, 400, 0.04, 2),
        # cutoff week and later: must never influence candidates or features
        (15, 1, 101, 0.02, 2), (16, 2, 300, 0.01, 1), (20, 3, 999, 0.09, 1),
    ]
    return pl.DataFrame(
        {"t_dat": [date(2020, 9, r[0]) for r in rows], "customer_idx": [r[1] for r in rows],
         "article_id": [r[2] for r in rows], "price": [r[3] for r in rows],
         "sales_channel_id": [r[4] for r in rows]},
        schema={"t_dat": pl.Date, "customer_idx": pl.UInt32, "article_id": pl.Int32,
                "price": pl.Float32, "sales_channel_id": pl.UInt8},
    )


@pytest.fixture
def articles():
    import polars as pl

    from fashion_recommender.features import ARTICLE_CATEGORICALS

    ids = [100, 101, 102, 103, 300, 400, 999]
    df = pl.DataFrame({"article_id": ids, "product_code": [1, 2, 1, 1, 3, 4, 9]},
                      schema={"article_id": pl.Int32, "product_code": pl.Int32})
    # Simple catalog attributes: two "departments", alternating.
    return df.with_columns([pl.Series(c, [f"{c}-{i % 2}" for i in range(len(ids))])
                            for c in ARTICLE_CATEGORICALS])


@pytest.fixture
def customer_info():
    import polars as pl

    return pl.DataFrame(
        {"customer_idx": [1, 2, 3, 4], "age": [22.0, 23.0, 60.0, None], "FN": [1, None, 1, None],
         "Active": [1, None, 1, None], "club_member_status": ["ACTIVE", "ACTIVE", None, "PRE-CREATE"],
         "fashion_news_frequency": ["Regularly", "NONE", None, "NONE"]},
        schema={"customer_idx": pl.UInt32, "age": pl.Float32, "FN": pl.UInt8, "Active": pl.UInt8,
                "club_member_status": pl.String, "fashion_news_frequency": pl.String},
    )


@pytest.fixture
def market():
    """Synthetic shop: 60 customers, 30 items, 5 weeks. Customers rebuy their favorites, so
    there is real signal for the ranker to learn."""
    from datetime import timedelta

    import numpy as np
    import polars as pl

    rng = np.random.default_rng(0)
    start = date(2020, 8, 1)
    rows = []
    for cust in range(1, 61):
        favorites = rng.choice(30, size=3, replace=False) + 1000
        for _ in range(15):
            item = rng.choice(favorites) if rng.random() < 0.7 else rng.integers(1000, 1030)
            rows.append((start + timedelta(days=int(rng.integers(0, 35))), cust, int(item)))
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
    return tx, articles, customers, start + timedelta(days=28)   # last week = validation
