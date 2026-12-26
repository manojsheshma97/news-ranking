import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
ASK = {"title": "Obama speaks on climate change", "source": "CNN", "topic": "obama", "when": "2016-06-01T12:00:00"}


def test_page_and_options_load():
    assert "Which news will spread?" in client.get("/").text
    options = client.get("/api/options").json()
    assert options["hours"] == [0, 1, 2, 4, 8]
    assert all(options["days"][topic] for topic in options["topics"])


@pytest.mark.parametrize("hours", [0, 1, 2, 4, 8])
def test_ranking_counts_its_own_hits(hours):
    day = client.get("/api/options").json()["days"]["obama"][5]
    found = client.get(f"/api/ranking?topic=obama&day={day}&hours={hours}").json()
    assert len(found["articles"]) == 10
    assert found["found"] == sum(a["hit"] for a in found["articles"])
    assert all(a["hit"] == (a["real_place"] <= 10) for a in found["articles"] if a["shares"] > 0)
    assert all((a["early"] is None) == (hours == 0) for a in found["articles"])


def test_every_list_can_be_opened():
    options = client.get("/api/options").json()
    for topic, days in options["days"].items():
        for day in days[::10]:
            assert client.get(f"/api/ranking?topic={topic}&day={day}&hours=2").status_code == 200


@pytest.mark.parametrize("query,status", [
    ("topic=obama&day=2001-01-01&hours=2", 404), ("topic=cricket&day=2016-06-01&hours=2", 422),
    ("topic=obama&day=2016-06-01&hours=3", 422), ("topic=obama&day=soon&hours=2", 422)])
def test_bad_ranking_requests(query, status):
    assert client.get(f"/api/ranking?{query}").status_code == status


def test_headline_score():
    known = client.post("/api/headline", json=ASK).json()
    assert 0 <= known["beats"] <= 100 and known["shares"] >= 0 and known["known_source"]
    assert not client.post("/api/headline", json={**ASK, "source": "Nobody Daily"}).json()["known_source"]


@pytest.mark.parametrize("change", [{"title": "    a    "}, {"title": "x" * 301}, {"topic": "cricket"}, {"when": "later"}])
def test_bad_headlines(change):
    assert client.post("/api/headline", json={**ASK, **change}).status_code == 422


def test_developer_page_shows_measured_numbers():
    page = client.get("/developer").text
    assert "How it works" in page and "/static/style.css" in client.get("/").text
    for name in ("style.css", "architecture.svg", "architecture-phone.svg"):
        assert client.get(f"/static/{name}").status_code == 200
    assert client.get("/static/index.html").status_code == 422
    d = client.get("/api/developer").json()
    names = {r["name"] for r in d["past"]["results"]}
    assert {d["past"]["used"], "Publisher average only", "Early shares only", "Neural network"} <= names
    assert all(row["low"] <= row["lead"] <= row["high"] for row in d["past"]["lead"])
