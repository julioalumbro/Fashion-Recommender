import sqlite3

import pytest
from fastapi.testclient import TestClient

from fashion_recommender import batch
from fashion_recommender.api import Settings, create_app


@pytest.fixture
def db(tmp_path):
    """A hand-made serving database: one ranked customer, one lapsed customer."""
    path = tmp_path / "recommendations.db"
    con = sqlite3.connect(path)
    con.executescript(batch.SCHEMA)
    con.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?)",
                    [("active", 1, 25.0, "25-34", 1, 1), ("lapsed", 2, 60.0, "55+", 0, 0)])
    con.executemany("INSERT INTO articles VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [(a, f"Item {a}", "Dress", "Garment", "Black", "Dresses", "Ladieswear", "S", "Nice")
                     for a in (10, 11, 12, 20)])
    con.executemany("INSERT INTO recommendations VALUES (?, ?, ?, ?, ?)",
                    [(1, 1, 11, 0.9, "repurchase"), (1, 2, 12, 0.5, "trending")])
    con.executemany("INSERT INTO fallback VALUES (?, ?, ?)", [("all", 1, 20), ("55+", 1, 12)])
    con.executemany("INSERT INTO purchases VALUES (?, ?, ?)", [(1, 10, "2020-09-01"), (1, 11, "2020-09-20")])
    con.executemany("INSERT INTO meta VALUES (?, ?)", [("cutoff", "2020-09-23"), ("generated_at", "now")])
    con.commit()
    con.close()
    return path


@pytest.fixture
def client(db, tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "11.jpg").write_bytes(b"\xff\xd8fake-jpeg")
    return TestClient(create_app(Settings(db, images)))


def test_health_reports_the_week_served(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["recommendations_for_week_of"] == "2020-09-23"


def test_ranked_customer_gets_model_picks_in_order(client):
    body = client.get("/api/customers/active/recommendations").json()
    assert body["personalized"] is True
    assert [r["article_id"] for r in body["recommendations"]] == [11, 12]
    assert body["recommendations"][0]["reason_text"] == "You've bought this before"


def test_lapsed_customer_gets_their_age_groups_trending_list(client):
    body = client.get("/api/customers/lapsed/recommendations").json()
    assert body["personalized"] is False
    assert [r["article_id"] for r in body["recommendations"]] == [12]


def test_unknown_customer_is_404(client):
    assert client.get("/api/customers/nobody/recommendations").status_code == 404
    assert client.get("/customers/nobody").status_code == 404


def test_pages_render(client):
    assert "Item 11" in client.get("/customers/active").text
    assert client.get("/").status_code == 200
    random = client.get("/customers/random", follow_redirects=False)
    assert random.status_code == 302 and random.headers["location"] == "/customers/active"


def test_images_fall_back_to_a_placeholder(client):
    assert client.get("/images/11.jpg").headers["content-type"] == "image/jpeg"
    assert client.get("/images/12.jpg").headers["content-type"].startswith("image/svg")
    assert client.get("/images/abc.jpg").status_code == 422             # ids must be integers
    assert client.get("/images/..%2F..%2Fsecret.jpg").status_code in (404, 422)   # no path traversal


def test_missing_database_is_503_not_a_crash(tmp_path):
    client = TestClient(create_app(Settings(tmp_path / "absent.db", tmp_path)))
    assert client.get("/health").status_code == 503
    assert client.get("/api/customers/x/recommendations").status_code == 503
    assert client.get("/").status_code == 200
