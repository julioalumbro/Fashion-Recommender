"""Web API + demo page over the precomputed recommendations.

Every request is an indexed SQLite lookup: no model, Polars or LightGBM at serving time (the batch
job did that work). The database is opened read-only, so the API can never modify it.

Run locally with `uv run fashion-recommender serve`, or `docker compose up`.
"""

import os
import random
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates

from fashion_recommender.config import SERVING_DIR

TEMPLATES = Jinja2Templates(directory=Path(__file__).parent / "templates")

REASONS = {
    "repurchase": "You've bought this before",
    "variants": "Another colour of something you bought",
    "bought_together": "Often bought with your recent purchases",
    "trending": "Trending in your age group",
}
PLACEHOLDER_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 480">'
    '<rect width="320" height="480" fill="#eeeae4"/>'
    '<text x="160" y="245" font-family="sans-serif" font-size="18" fill="#9a948c" text-anchor="middle">'
    'no photo</text></svg>'
)

ARTICLE_FIELDS = ("prod_name", "product_type_name", "colour_group_name", "department_name",
                  "index_group_name", "detail_desc")


@dataclass(frozen=True)
class Settings:
    db_path: Path
    images_dir: Path

    @classmethod
    def from_env(cls) -> "Settings":
        root = Path(os.environ.get("FASHION_SERVING_DIR", SERVING_DIR))
        return cls(root / "recommendations.db", root / "images")


class Store:
    """Read-only queries over the batch job's SQLite file."""

    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """A fresh read-only connection per call (cheap for SQLite), always closed afterwards."""
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        con = sqlite3.connect(f"file:{self.path.as_posix()}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            yield con
        finally:
            con.close()

    def meta(self) -> dict[str, str]:
        with self._connect() as con:
            return {r["key"]: r["value"] for r in con.execute("SELECT key, value FROM meta")}

    def demo_customers(self) -> list[str]:
        with self._connect() as con:
            return [r[0] for r in con.execute("SELECT customer_id FROM customers WHERE demo = 1 ORDER BY customer_id")]

    def customer(self, customer_id: str) -> dict | None:
        with self._connect() as con:
            row = con.execute("SELECT customer_id, customer_idx, age, bucket, personalized FROM customers "
                              "WHERE customer_id = ?", (customer_id,)).fetchone()
            if row is None:
                return None
            idx = row["customer_idx"]
            if row["personalized"]:
                recs = con.execute(
                    f"SELECT r.rank, r.article_id, r.score, r.reason, {_fields('a')} FROM recommendations r "
                    "JOIN articles a USING (article_id) WHERE r.customer_idx = ? ORDER BY r.rank", (idx,)
                ).fetchall()
            else:
                recs = self._fallback(con, row["bucket"])
            history = con.execute(
                f"SELECT p.article_id, p.t_dat, {_fields('a')} FROM purchases p JOIN articles a USING (article_id) "
                "WHERE p.customer_idx = ? ORDER BY p.t_dat DESC, p.article_id", (idx,)
            ).fetchall()
        return {
            "customer_id": row["customer_id"],
            "age": row["age"],
            "age_group": row["bucket"],
            "personalized": bool(row["personalized"]),
            "recommendations": [_item(r, reason=r["reason"]) for r in recs],
            "recent_purchases": [_item(r, bought_on=r["t_dat"]) for r in history],
        }

    @staticmethod
    def _fallback(con: sqlite3.Connection, bucket: str) -> list[sqlite3.Row]:
        query = (f"SELECT f.rank, f.article_id, NULL AS score, 'trending' AS reason, {_fields('a')} "
                 "FROM fallback f JOIN articles a USING (article_id) WHERE f.bucket = ? ORDER BY f.rank")
        return con.execute(query, (bucket,)).fetchall() or con.execute(query, ("all",)).fetchall()


def _fields(alias: str) -> str:
    return ", ".join(f"{alias}.{f}" for f in ARTICLE_FIELDS)


def _item(row: sqlite3.Row, **extra) -> dict:
    item = {"article_id": row["article_id"], **{f: row[f] for f in ARTICLE_FIELDS}}
    if "reason" in extra:
        item["reason"] = extra["reason"]
        item["reason_text"] = REASONS.get(extra["reason"] or "", "")
    if "bought_on" in extra:
        item["bought_on"] = extra["bought_on"]
    return item


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    store = Store(settings.db_path)
    app = FastAPI(title="Fashion Recommender",
                  description="Precomputed next-week recommendations for H&M customers.")

    def lookup(customer_id: str) -> dict:
        try:
            found = store.customer(customer_id)
        except FileNotFoundError:
            raise HTTPException(503, "Recommendations not built yet: run `fashion-recommender batch`.") from None
        if found is None:
            raise HTTPException(404, f"Unknown customer: {customer_id}")
        return found

    @app.get("/health")
    def health():
        try:
            meta = store.meta()
        except (FileNotFoundError, sqlite3.Error) as e:
            return JSONResponse({"status": "unavailable", "detail": str(e)}, status_code=503)
        return {"status": "ok", "recommendations_for_week_of": meta.get("cutoff"),
                "generated_at": meta.get("generated_at")}

    @app.get("/api/customers/{customer_id}/recommendations")
    def recommendations(customer_id: str):
        found = lookup(customer_id)
        return {k: found[k] for k in ("customer_id", "personalized", "recommendations")}

    @app.get("/api/demo-customers")
    def demo_customers():
        return {"customer_ids": store.demo_customers()}

    @app.get("/images/{article_id}.jpg")
    def image(article_id: int):
        path = settings.images_dir / f"{article_id}.jpg"   # article_id is an int: no path traversal
        if path.exists():
            return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})
        return Response(PLACEHOLDER_SVG, media_type="image/svg+xml")

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        try:
            meta, demo = store.meta(), store.demo_customers()
        except FileNotFoundError:
            meta, demo = {}, []
        return TEMPLATES.TemplateResponse(request, "index.html", {"meta": meta, "demo": demo[:24]})

    @app.get("/customers/random")
    def random_customer():
        demo = store.demo_customers()
        if not demo:
            raise HTTPException(404, "No demo customers in this database.")
        return RedirectResponse(f"/customers/{random.choice(demo)}", status_code=302)

    @app.get("/customers", response_class=HTMLResponse)
    def search(customer_id: str = ""):
        return RedirectResponse(f"/customers/{customer_id.strip()}" if customer_id.strip() else "/", status_code=302)

    @app.get("/customers/{customer_id}", response_class=HTMLResponse)
    def customer_page(request: Request, customer_id: str):
        try:
            found = lookup(customer_id)
        except HTTPException as e:
            return TEMPLATES.TemplateResponse(request, "error.html", {"detail": e.detail}, status_code=e.status_code)
        return TEMPLATES.TemplateResponse(request, "customer.html", {"c": found, "meta": store.meta()})

    return app


app = create_app()
