from datetime import date

import pytest

import fashion_recommender  # noqa: F401  (sets environment flags; must load before polars)


@pytest.fixture
def transactions():
    """Three weeks of tiny, hand-checkable purchase history.

    Days 1-14 are training data; days 15-21 are the validation week.
    """
    import polars as pl  # imported here so the package's environment setup runs first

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
