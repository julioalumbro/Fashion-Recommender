"""Product photos for the demo page: only the items the demo customers will see.

The photos come from the competition's full archive (~29 GB, downloaded once to data/raw and kept
for the CLIP image-embedding work). Only the ~2,300 photos a demo page can show are pulled out and
shrunk to thumbnails. Per-file API downloads were tried first, but Kaggle's per-file quota ran out
after ~300 photos and it then answered "404 not found" for files that exist.

Everything stays in data/ (gitignored): the competition rules allow the data for non-commercial
competition use only, so the photos are never committed or published.
"""

import sqlite3
import zipfile
from collections.abc import Sequence
from pathlib import Path

from fashion_recommender.config import KAGGLE_COMPETITION, RAW_DIR, SERVING_DIR

DB_PATH = SERVING_DIR / "recommendations.db"
IMAGES_DIR = SERVING_DIR / "images"
ARCHIVE = RAW_DIR / f"{KAGGLE_COMPETITION}.zip"
THUMB_WIDTH = 320


def archive_member(article_id: int) -> str:
    """The archive stores photos as images/<first 3 digits>/<10-digit zero-padded id>.jpg."""
    padded = f"{article_id:010d}"
    return f"images/{padded[:3]}/{padded}.jpg"


def demo_article_ids(db: Path = DB_PATH) -> list[int]:
    """Every item that can appear on a demo customer's page."""
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        rows = con.execute("""
            SELECT r.article_id FROM recommendations r JOIN customers c USING (customer_idx) WHERE c.demo = 1
            UNION SELECT p.article_id FROM purchases p JOIN customers c USING (customer_idx) WHERE c.demo = 1
            UNION SELECT article_id FROM fallback
        """).fetchall()
    finally:
        con.close()
    return sorted(r[0] for r in rows)


def download_archive(archive: Path = ARCHIVE) -> Path:
    """Fetch the full competition archive once (requires a Kaggle token and accepted rules)."""
    if archive.exists():
        return archive
    from kaggle.api.kaggle_api_extended import KaggleApi  # lazily: it reads credentials on import

    api = KaggleApi()
    api.authenticate()
    api.competition_download_files(KAGGLE_COMPETITION, path=archive.parent, quiet=False)
    return archive


def thumbnail(src, dest: Path, width: int = THUMB_WIDTH) -> None:
    """Shrink a photo (path or file object) to ``width`` pixels wide and save it as JPEG."""
    from PIL import Image

    with Image.open(src) as img:
        img = img.convert("RGB")
        img.thumbnail((width, width * 2))
        dest.parent.mkdir(parents=True, exist_ok=True)
        img.save(dest, "JPEG", quality=85, optimize=True)


def extract(article_ids: Sequence[int], archive: Path = ARCHIVE, dest: Path = IMAGES_DIR) -> tuple[int, int]:
    """Thumbnail every requested photo not already on disk. Returns (extracted, not in the archive).

    A few articles genuinely have no photo; their pages show a placeholder.
    """
    dest.mkdir(parents=True, exist_ok=True)
    todo = [a for a in article_ids if not (dest / f"{a}.jpg").exists()]
    extracted = absent = 0
    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist())
        for article_id in todo:
            member = archive_member(article_id)
            if member not in names:
                absent += 1
                continue
            with zf.open(member) as f:
                thumbnail(f, dest / f"{article_id}.jpg")
            extracted += 1
    return extracted, absent
