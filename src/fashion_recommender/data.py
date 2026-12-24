"""Download the raw CSVs and convert them to compact Parquet.

The raw transactions file is ~3.5 GB of CSV with 64-character hex customer IDs. Converting
it once to Parquet with integer customer indexes and narrow dtypes makes every later step
load in seconds instead of minutes, and cuts memory use by roughly 5x.
"""

import zipfile
from pathlib import Path

import polars as pl

from fashion_recommender.config import KAGGLE_COMPETITION, PROCESSED_DIR, RAW_DIR, RAW_FILES


def download(raw_dir: Path = RAW_DIR) -> None:
    """Fetch only the tabular files (skips the ~30 GB of images) via the Kaggle API.

    Requires a Kaggle API token and acceptance of the competition rules on kaggle.com.
    """
    from kaggle.api.kaggle_api_extended import KaggleApi  # imported lazily: it reads credentials on import

    api = KaggleApi()
    api.authenticate()
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in RAW_FILES:
        if (raw_dir / name).exists():
            print(f"{name}: already present")
            continue
        print(f"{name}: downloading...")
        api.competition_download_file(KAGGLE_COMPETITION, name, path=raw_dir, quiet=False)
        archive = raw_dir / f"{name}.zip"
        if archive.exists():
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(raw_dir)
            archive.unlink()


def prepare(raw_dir: Path = RAW_DIR, out_dir: Path = PROCESSED_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Customers define the integer index used everywhere else.
    customers = (
        pl.read_csv(raw_dir / "customers.csv", schema_overrides={"postal_code": pl.String})
        .with_row_index("customer_idx")
        .with_columns(
            pl.col("customer_idx").cast(pl.UInt32),
            pl.col("age").cast(pl.Float32),
            pl.col("FN").fill_null(0).cast(pl.UInt8),
            pl.col("Active").fill_null(0).cast(pl.UInt8),
        )
    )
    customers.write_parquet(out_dir / "customers.parquet")

    articles = pl.read_csv(
        raw_dir / "articles.csv",
        schema_overrides={"article_id": pl.Int32, "product_code": pl.Int32, "detail_desc": pl.String},
    )
    articles.write_parquet(out_dir / "articles.parquet")

    id_map = customers.lazy().select("customer_id", "customer_idx")
    (
        pl.scan_csv(
            raw_dir / "transactions_train.csv",
            schema_overrides={
                "customer_id": pl.String,
                "article_id": pl.Int32,
                "price": pl.Float32,
                "sales_channel_id": pl.UInt8,
            },
        )
        .with_columns(pl.col("t_dat").str.to_date("%Y-%m-%d"))
        .join(id_map, on="customer_id", how="inner")
        .select("t_dat", "customer_idx", "article_id", "price", "sales_channel_id")
        .sink_parquet(out_dir / "transactions.parquet")
    )
    print(f"Wrote Parquet files to {out_dir}")


def load_transactions(processed_dir: Path = PROCESSED_DIR) -> pl.DataFrame:
    return pl.read_parquet(processed_dir / "transactions.parquet")


def load_articles(processed_dir: Path = PROCESSED_DIR) -> pl.DataFrame:
    return pl.read_parquet(processed_dir / "articles.parquet")


def load_customers(processed_dir: Path = PROCESSED_DIR) -> pl.DataFrame:
    return pl.read_parquet(processed_dir / "customers.parquet")
