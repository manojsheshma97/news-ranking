"""Rankings and headline scores, from the files ml.train saved."""
import json
from datetime import date, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ml.features import HOURS, TOPICS

MODELS = Path(__file__).resolve().parent.parent / "models"
_articles = pd.read_csv(MODELS / "test_articles.csv.gz", parse_dates=["PublishDate"])
_articles["day"] = _articles["PublishDate"].dt.date
_headline = joblib.load(MODELS / "headline.joblib")
_accuracy = json.loads((MODELS / "accuracy.json").read_text())
_experiments = json.loads((MODELS / "experiments.json").read_text())
_groups = {key: rows for key, rows in _articles.groupby(["Topic", "day"]) if len(rows) >= 30}
_sources = _articles["Source"].value_counts().head(300).index.sort_values().tolist()


class NotFound(ValueError):
    pass


def options() -> dict:
    days = {topic: sorted(str(day) for name, day in _groups if name == topic) for topic in TOPICS}
    return {"topics": TOPICS, "hours": HOURS, "days": days, "sources": _sources}


def accuracy() -> dict:
    return _accuracy


def developer() -> dict:
    return {"test": _accuracy, "past": _experiments}


def ranking(topic: str, day: date, hours: int) -> dict:
    rows = _groups.get((topic, day))
    if rows is None:
        raise NotFound("There are not enough articles for this topic on this day")
    rows = rows.assign(real=rows["Facebook"].rank(method="min", ascending=False).astype(int))
    line = max(int(rows["Facebook"].nlargest(10).min()), 1)  # shares needed to be in the real top ten
    early = f"m{hours * 60}"
    first = rows.sort_values([f"p{hours}", "IDLink"], ascending=False).head(10)
    return {
        "total": len(rows), "found": int((first["Facebook"] >= line).sum()),
        "articles": [{
            "title": row["Title"], "source": row["Source"] if isinstance(row["Source"], str) else "Unknown source",
            "early": max(int(row[early]), 0) if hours else None,
            "shares": int(row["Facebook"]), "real_place": int(row["real"]), "hit": bool(row["Facebook"] >= line),
        } for _, row in first.iterrows()],
    }


def headline(title: str, source: str, topic: str, when: datetime) -> dict:
    article = pd.DataFrame({"Title": [title], "Source": [source], "Topic": [topic], "PublishDate": [pd.Timestamp(when)]})
    with np.errstate(all="ignore"):
        table = _headline["features"].transform(article)
    model = _headline["model"]
    value = float(model.predict(table[list(model.feature_names_in_)])[0])
    others = _articles.loc[_articles["Topic"] == topic, "p0"]
    return {"shares": max(round(float(np.expm1(value))), 0), "beats": round(float((others < value).mean()) * 100),
            "known_source": source in _headline["features"].source.scores}
