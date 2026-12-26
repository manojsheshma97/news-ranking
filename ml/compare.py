"""Compares kinds of model and each group of inputs on past months. Never touches the test dates.

February, March and April 2016 are each ranked by models that saw only earlier articles, two days apart.
It also works out how sure the final test is. Run it after ml.train; it writes models/experiments.json.

    .venv/bin/python -m ml.compare
"""
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.features import HOURS, TOPICS, Features, columns, log_shares
from ml.train import MODELS, SMALLEST_LIST, daily, load, score

MONTHS = ["2016-02-01", "2016-03-01", "2016-04-01"]
USED = "Gradient boosting"
PUBLISHER, WORDS = ["source", "source_seen"], ["words"]


def boosting():
    return HistGradientBoostingRegressor(max_iter=250, learning_rate=0.06, random_state=0, categorical_features=["topic"])


# These need plain numbers without gaps, see numbers().
OTHERS = {
    "Linear": lambda: make_pipeline(StandardScaler(), Ridge(1.0)),
    "Neural network": lambda: make_pipeline(StandardScaler(), MLPRegressor(
        (64, 32), alpha=0.01, batch_size=512, max_iter=15, early_stopping=True, random_state=0)),
    "Extra trees": lambda: ExtraTreesRegressor(150, min_samples_leaf=5, max_features=0.5, n_jobs=3, random_state=0),
}


def numbers(table: pd.DataFrame) -> pd.DataFrame:
    """One column per topic, and a missing early count becomes zero plus a mark that it was missing."""
    early = [c for c in table if c[1:].isdigit()]
    table = table.assign(**{f"topic_{t}": (table["topic"] == i).astype(int) for i, t in enumerate(TOPICS)},
                         **{f"no_{c}": table[c].isna().astype(int) for c in early})
    return table.drop(columns="topic").fillna(0)


def inputs(hours: int) -> dict:
    """What each step may use. Each one adds to the one before."""
    everything = columns(hours)
    early = [c for c in everything if c[1:].isdigit()]
    basic = [c for c in everything if c not in PUBLISHER + WORDS + early]
    return {"Topic, time and headline length": basic, "Add the publisher": basic + PUBLISHER,
            "Add the words": basic + PUBLISHER + WORDS, "Everything but the publisher": basic + WORDS + early}


def month(start: str) -> list:
    warnings.filterwarnings("ignore")  # the network stops early on purpose; early shares can all be equal
    begin = pd.Timestamp(start)
    articles = load()
    known = articles[articles["PublishDate"] < begin - pd.Timedelta(days=2)].reset_index(drop=True)
    test = articles[(articles["PublishDate"] >= begin) & (articles["PublishDate"] < begin + pd.offsets.MonthBegin(1))].reset_index(drop=True)
    y, features, rows, same = log_shares(known), Features(), [], {}

    def add(group, name, hours, guess, seconds=0.0):
        rows.append({"month": start[:7], "group": group, "name": name, "hours": hours, "seconds": seconds, **score(test, guess)})

    with np.errstate(all="ignore"):
        known_x, test_x = features.fit_transform(known, y), features.transform(test)
        for hours in HOURS:
            add("simple", "Publisher average only", hours, test_x["source"].to_numpy())
            if hours:
                add("simple", "Early shares only", hours, test[f"m{hours * 60}"].clip(lower=0).to_numpy(dtype=float))
            use = columns(hours)
            began = time.perf_counter()
            guess = boosting().fit(known_x[use], y).predict(test_x[use])
            add("model", USED, hours, guess, time.perf_counter() - began)
            a, b = numbers(known_x[use]), numbers(test_x[use])
            for name, make in OTHERS.items():
                began = time.perf_counter()
                guess = make().fit(a, y).predict(b)
                add("model", name, hours, guess, time.perf_counter() - began)
            for name, some in inputs(hours).items():
                if not any(c[1:].isdigit() for c in some):  # without early shares the waiting time changes nothing
                    if name not in same:
                        same[name] = boosting().fit(known_x[some], y).predict(test_x[some])
                    guess = same[name]
                else:
                    guess = boosting().fit(known_x[some], y).predict(test_x[some])
                add("step" if name != "Everything but the publisher" else "without", name, hours, guess)
    return rows


def found(test: pd.DataFrame, guess: np.ndarray) -> np.ndarray:
    """The share of the real top ten found in each daily list."""
    return np.array(daily(test, guess)[0])


def final_test() -> dict:
    """The saved test predictions: by topic, and how far the lead over the best simple ranking could be luck."""
    test = pd.read_csv(MODELS / "test_articles.csv.gz", parse_dates=["PublishDate"])
    publisher = joblib.load(MODELS / "headline.joblib")["features"].source.predict(test["Source"])
    days = test["PublishDate"].dt.date
    big = test.groupby(["Topic", days])["Topic"].transform("size") >= SMALLEST_LIST
    # Whole dates are drawn again, because the four topics of one date are not independent.
    dates = np.array([d for _, d in test[big].groupby(["Topic", days]).groups])
    unique, draw, lead = np.unique(dates), np.random.RandomState(0), []
    picks = [draw.choice(len(unique), len(unique)) for _ in range(2000)]
    for hours in HOURS:
        model, best = found(test, test[f"p{hours}"].to_numpy()), found(test, publisher)
        name = "Publisher average only"
        if hours:
            early = found(test, test[f"m{hours * 60}"].clip(lower=0).to_numpy(dtype=float))
            if early.mean() > best.mean():
                name, best = "Early shares only", early
        per_date = [(model - best)[dates == d] for d in unique]
        sums, counts = np.array([p.sum() for p in per_date]), np.array([len(p) for p in per_date])
        gains = [sums[p].sum() / counts[p].sum() for p in picks]
        lead.append({"hours": hours, "against": name, "lead": round(float((model - best).mean()), 3),
                     "low": round(float(np.percentile(gains, 2.5)), 3), "high": round(float(np.percentile(gains, 97.5)), 3)})
    topics = [{"topic": t, "lists": score(rows, rows["p2"].to_numpy())["lists"],
               "model": [score(rows, rows[f"p{h}"].to_numpy())["top10"] for h in HOURS],
               "publisher": score(rows, publisher[rows.index])["top10"]} for t, rows in test.groupby("Topic")]
    return {"lead": lead, "topics": topics}


def main() -> dict:
    with ProcessPoolExecutor(3) as pool:
        rows = pd.DataFrame([r for part in pool.map(month, MONTHS) for r in part])
    results = []
    for (group, name), some in rows.groupby(["group", "name"], sort=False):
        by_wait = some.groupby("hours")["top10"].mean()
        results.append({"group": group, "name": name, "top10": round(float(by_wait.mean()), 3), "seconds": round(float(some["seconds"].mean()), 1),
                        "by_wait": {str(h): round(float(v), 3) for h, v in by_wait.items()},
                        "by_month": {m: round(float(v), 3) for m, v in some.groupby("month")["top10"].mean().items()}})
    lists = int(rows[(rows["name"] == USED) & (rows["hours"] == 0)]["lists"].sum())
    report = {"used": USED, "months": [m[:7] for m in MONTHS], "lists": lists, "results": results, **final_test()}
    (MODELS / "experiments.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


if __name__ == "__main__":
    for row in main()["results"]:
        print(row["group"], row["name"], row["top10"], row["by_wait"], row["by_month"], row["seconds"])
