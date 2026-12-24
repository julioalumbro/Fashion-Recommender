"""Stage 2 features for (customer, candidate item) pairs.

Same leakage rule as candidate generation: every feature for a given ``cutoff`` is computed
only from purchases strictly before it. ``tests/test_features.py`` rewrites the future and
checks that no feature changes.
"""

from collections.abc import Sequence
from datetime import date, timedelta

import polars as pl

from fashion_recommender.candidates import age_bucket, history

ARTICLE_CATEGORICALS = [
    "product_type_no", "product_group_name", "graphical_appearance_no", "colour_group_code",
    "perceived_colour_value_id", "perceived_colour_master_id", "department_no", "index_code",
    "index_group_no", "section_no", "garment_group_no",
]
CUSTOMER_CATEGORICALS = ["club_member_status", "fashion_news_frequency", "age_bucket"]
CATEGORICAL_FEATURES = ARTICLE_CATEGORICALS + CUSTOMER_CATEGORICALS


def _since(cutoff: date, days: int) -> pl.Expr:
    return pl.col("t_dat") >= cutoff - timedelta(days=days)


def encode_articles(articles: pl.DataFrame) -> pl.DataFrame:
    """Static catalog attributes as small integer codes LightGBM can treat as categories.

    Dense ranks are deterministic, so a code means the same thing in every training week.
    """
    return articles.select(
        "article_id", "product_code",
        *[pl.col(c).cast(pl.String).rank("dense").cast(pl.Int32).alias(c) for c in ARTICLE_CATEGORICALS],
    )


def encode_customers(customer_info: pl.DataFrame) -> pl.DataFrame:
    return customer_info.select(
        "customer_idx",
        pl.col("age").cast(pl.Float32),
        pl.col("FN").cast(pl.Int8).alias("fashion_news_signup"),
        pl.col("Active").cast(pl.Int8).alias("active_flag"),
        *[pl.col(c).cast(pl.String).fill_null("none").rank("dense").cast(pl.Int32).alias(c)
          for c in ("club_member_status", "fashion_news_frequency")],
        age_bucket(pl.col("age")).rank("dense").cast(pl.Int32).alias("age_bucket"),
    )


def item_features(transactions: pl.DataFrame, cutoff: date, customer_info: pl.DataFrame) -> pl.DataFrame:
    """Momentum, newness and typical price/buyer per article, as of the cutoff."""
    past = history(transactions, cutoff)
    sales = past.group_by("article_id").agg(
        _since(cutoff, 1).sum().cast(pl.Float32).alias("item_sales_1d"),
        _since(cutoff, 7).sum().cast(pl.Float32).alias("item_sales_7d"),
        _since(cutoff, 28).sum().cast(pl.Float32).alias("item_sales_28d"),
        pl.len().cast(pl.Float32).alias("item_sales_all"),
        pl.col("t_dat").min().alias("first_sale"),
        pl.col("t_dat").max().alias("last_sale"),
        pl.col("price").filter(_since(cutoff, 28)).mean().cast(pl.Float32).alias("item_price_28d"),
    ).with_columns(
        # >1 means the item is selling faster this week than its monthly average.
        (pl.col("item_sales_7d") / (pl.col("item_sales_28d") / 4 + 1)).alias("item_trend"),
        (pl.lit(cutoff) - pl.col("first_sale")).dt.total_days().cast(pl.Float32).alias("item_age_days"),
        (pl.lit(cutoff) - pl.col("last_sale")).dt.total_days().cast(pl.Float32).alias("item_days_since_sale"),
    ).drop("first_sale", "last_sale")

    buyer_age = (
        history(transactions, cutoff, 28)
        .join(customer_info.select("customer_idx", "age"), on="customer_idx")
        .group_by("article_id")
        .agg(pl.col("age").mean().cast(pl.Float32).alias("item_buyer_age"))
    )
    return sales.join(buyer_age, on="article_id", how="left")


def customer_features(transactions: pl.DataFrame, cutoff: date, customers: Sequence[int]) -> pl.DataFrame:
    """Activity, recency, spend and channel habits per customer, as of the cutoff."""
    past = history(transactions, cutoff).filter(pl.col("customer_idx").is_in(customers))
    return past.group_by("customer_idx").agg(
        pl.len().cast(pl.Float32).alias("cust_purchases_all"),
        _since(cutoff, 28).sum().cast(pl.Float32).alias("cust_purchases_28d"),
        ((pl.lit(cutoff) - pl.col("t_dat").max()).dt.total_days()).cast(pl.Float32).alias("cust_days_since_last"),
        pl.col("price").mean().cast(pl.Float32).alias("cust_mean_price"),
        (pl.col("sales_channel_id") == 2).mean().cast(pl.Float32).alias("cust_online_share"),
    )


def customer_item_features(transactions: pl.DataFrame, cutoff: date, candidates: pl.DataFrame,
                           articles_enc: pl.DataFrame) -> pl.DataFrame:
    """How this specific customer relates to this specific item, its product, and its category."""
    customers = candidates.get_column("customer_idx").unique().to_list()
    past = (
        history(transactions, cutoff)
        .filter(pl.col("customer_idx").is_in(customers))
        .join(articles_enc.select("article_id", "product_code", "index_group_no", "product_group_name"),
              on="article_id", how="left")
    )
    total = past.group_by("customer_idx").agg(pl.len().alias("_total"))

    item = past.group_by("customer_idx", "article_id").agg(
        pl.len().cast(pl.Float32).alias("ci_times_bought"),
        (pl.lit(cutoff) - pl.col("t_dat").max()).dt.total_days().cast(pl.Float32).alias("ci_days_since_bought"),
    )
    product = past.group_by("customer_idx", "product_code").agg(
        pl.len().cast(pl.Float32).alias("ci_product_times_bought"))
    index_group = past.group_by("customer_idx", "index_group_no").agg(pl.len().alias("_n")) \
        .join(total, on="customer_idx") \
        .select("customer_idx", "index_group_no",
                (pl.col("_n") / pl.col("_total")).cast(pl.Float32).alias("ci_index_group_share"))
    product_group = past.group_by("customer_idx", "product_group_name").agg(pl.len().alias("_n")) \
        .join(total, on="customer_idx") \
        .select("customer_idx", "product_group_name",
                (pl.col("_n") / pl.col("_total")).cast(pl.Float32).alias("ci_product_group_share"))

    keyed = candidates.select("customer_idx", "article_id").join(
        articles_enc.select("article_id", "product_code", "index_group_no", "product_group_name"),
        on="article_id", how="left")
    return (
        keyed.join(item, on=["customer_idx", "article_id"], how="left")
        .join(product, on=["customer_idx", "product_code"], how="left")
        .join(index_group, on=["customer_idx", "index_group_no"], how="left")
        .join(product_group, on=["customer_idx", "product_group_name"], how="left")
        .with_columns(pl.col("ci_times_bought", "ci_product_times_bought", "ci_index_group_share",
                             "ci_product_group_share").fill_null(0.0))
        .select("customer_idx", "article_id", "ci_times_bought", "ci_days_since_bought",
                "ci_product_times_bought", "ci_index_group_share", "ci_product_group_share")
    )


def build(transactions: pl.DataFrame, cutoff: date, candidates: pl.DataFrame, articles: pl.DataFrame,
          customer_info: pl.DataFrame) -> pl.DataFrame:
    """One row per candidate: candidate signals + item + customer + customer-item features."""
    articles_enc = encode_articles(articles)
    customers_enc = encode_customers(customer_info)
    customers = candidates.get_column("customer_idx").unique().to_list()
    out = (
        candidates
        .join(articles_enc.drop("product_code"), on="article_id", how="left")
        .join(item_features(transactions, cutoff, customer_info), on="article_id", how="left")
        .join(customers_enc, on="customer_idx", how="left")
        .join(customer_features(transactions, cutoff, customers), on="customer_idx", how="left")
        .join(customer_item_features(transactions, cutoff, candidates, articles_enc),
              on=["customer_idx", "article_id"], how="left")
    )
    return out.with_columns(
        (pl.col("item_price_28d") / pl.col("cust_mean_price")).alias("price_vs_usual"),
        (pl.col("age") - pl.col("item_buyer_age")).abs().alias("age_gap_to_buyers"),
    )


def feature_columns(df: pl.DataFrame) -> list[str]:
    """Every column except identifiers and the label."""
    return [c for c in df.columns if c not in ("customer_idx", "article_id", "label", "group")]
