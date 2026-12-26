"""Trains one model per waiting time, tests them on later articles and saves what the app needs.

    .venv/bin/python -m ml.train
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

from ml.features import HOURS, Features, columns, log_shares

ROOT = Path(__file__).parent.parent
MODELS = ROOT / "models"
TRAIN_BEFORE = "2016-05-01"
# Share counts are final two days after publishing, so two days are left out between training and testing.
TEST_FROM = "2016-05-03"
SMALLEST_LIST = 30


def load() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "articles.csv.gz", parse_dates=["PublishDate"])


def daily(test: pd.DataFrame, prediction: np.ndarray) -> tuple:
    """Ranks each day of each topic and compares the first ten with the ten that were really shared most."""
    # Equal scores are put in a random order, so no method gains from the order of the file.
    table = test.assign(p=prediction, tie=np.random.RandomState(0).rand(len(test)))
    found, reach = [], []
    for _, day in table.groupby(["Topic", table["PublishDate"].dt.date]):
        if len(day) < SMALLEST_LIST:
            continue
        first = day.sort_values(["p", "tie"], ascending=False).head(10)["Facebook"]
        best = day["Facebook"].nlargest(10)
        found.append((first >= max(best.min(), 1)).mean())
        reach.append(first.sum() / max(best.sum(), 1))
    return found, reach


def score(test: pd.DataFrame, prediction: np.ndarray) -> dict:
    found, reach = daily(test, prediction)
    return {"order": round(float(spearmanr(prediction, test["Facebook"])[0]), 3),
            "top10": round(float(np.mean(found)), 3), "reach": round(float(np.mean(reach)), 3), "lists": len(found)}


def train() -> dict:
    articles = load()
    known = articles[articles["PublishDate"] < TRAIN_BEFORE].reset_index(drop=True)
    test = articles[articles["PublishDate"] >= TEST_FROM].reset_index(drop=True)
    y = log_shares(known)
    features = Features()
    with np.errstate(all="ignore"):  # numpy on Apple chips warns about sums that are fine
        known_x, test_x = features.fit_transform(known, y), features.transform(test)
    if not np.isfinite(test_x["words"]).all():
        raise RuntimeError("The word model gave a result that is not a number")

    models, results = {}, []
    for hours in HOURS:
        use = columns(hours)
        models[hours] = HistGradientBoostingRegressor(
            max_iter=250, learning_rate=0.06, random_state=0, categorical_features=["topic"]).fit(known_x[use], y)
        test[f"p{hours}"] = models[hours].predict(test_x[use]).round(4)
        row = {"hours": hours, "model": score(test, test[f"p{hours}"].to_numpy()),
               "publisher": score(test, test_x["source"].to_numpy())}
        if hours:
            row["early"] = score(test, test[f"m{hours * 60}"].clip(lower=0).to_numpy(dtype=float))
        results.append(row)

    report = {"trained_on": len(known), "tested_on": len(test), "test_from": str(test["PublishDate"].min().date()),
              "test_to": str(test["PublishDate"].max().date()), "results": results}
    MODELS.mkdir(exist_ok=True)
    joblib.dump({"features": features, "model": models[0]}, MODELS / "headline.joblib", compress=3)
    test.to_csv(MODELS / "test_articles.csv.gz", index=False)
    (MODELS / "accuracy.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


if __name__ == "__main__":
    for row in train()["results"]:
        print(row)
