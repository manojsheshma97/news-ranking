from datetime import date, datetime
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from app import ranking

STATIC = Path(__file__).resolve().parent.parent / "static"
Topic = Literal["economy", "microsoft", "obama", "palestine"]
app = FastAPI(title="News Ranking")


class Headline(BaseModel):
    title: str = Field(min_length=5, max_length=300)
    source: str = Field("", max_length=100)
    topic: Topic
    when: datetime

    @field_validator("title", "source", mode="before")
    @classmethod
    def trim(cls, value):
        return value.strip() if isinstance(value, str) else value


@app.get("/")
def page():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/developer")
def developer_page():
    return FileResponse(STATIC / "developer.html", headers={"Cache-Control": "no-cache"})


@app.get("/static/{name}")
def shared_file(name: Literal["style.css", "architecture.svg", "architecture-phone.svg"]):
    return FileResponse(STATIC / name, headers={"Cache-Control": "no-cache"})


@app.get("/api/options")
def options():
    return ranking.options()


@app.get("/api/accuracy")
def accuracy():
    return ranking.accuracy()


@app.get("/api/developer")
def developer():
    """Every measured number on the Developer page."""
    return ranking.developer()


@app.get("/api/ranking")
def rank(topic: Topic, day: date, hours: Literal["0", "1", "2", "4", "8"] = "2"):
    try:
        return ranking.ranking(topic, day, int(hours))
    except ranking.NotFound as error:
        raise HTTPException(404, str(error))


@app.post("/api/headline")
def headline(body: Headline):
    return ranking.headline(body.title, body.source, body.topic, body.when.replace(tzinfo=None))
