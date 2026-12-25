import json

import numpy as np
import pandas as pd

from ml.features import HOURS, Features, columns, log_shares
from ml.train import MODELS, TEST_FROM, TRAIN_BEFORE, load, score


def test_a_ranking_never_uses_later_share_counts():
    for hours in HOURS:
        used = [int(c[1:]) for c in columns(hours) if c[1:].isdigit()]
        assert all(minutes <= hours * 60 for minutes in used)
        assert (max(used) if used else 0) == hours * 60


def test_the_final_count_is_not_a_feature():
    sample = load().head(400).reset_index(drop=True)
    features = Features()
    with np.errstate(all="ignore"):
        features.fit_transform(sample, log_shares(sample))
        before = features.transform(sample)
        after = features.transform(sample.assign(Facebook=999999))
    pd.testing.assert_frame_equal(before, after)


def test_training_and_testing_are_two_days_apart():
    # Counts are final after two days, so nothing in training may still be growing when testing starts.
    assert pd.Timestamp(TEST_FROM) - pd.Timestamp(TRAIN_BEFORE) >= pd.Timedelta(days=2)
    assert pd.read_csv(MODELS / "test_articles.csv.gz")["PublishDate"].min() >= TEST_FROM


def test_data_is_clean():
    articles = load()
    assert articles["IDLink"].is_unique and articles["Title"].notna().all()
    assert (articles["Facebook"] >= 0).all()
    assert (articles["m480"] <= articles["Facebook"]).all()


def test_score_knows_perfect_and_useless():
    day = pd.DataFrame({"Topic": "obama", "PublishDate": pd.Timestamp("2016-06-01"), "Facebook": np.arange(1, 101)})
    assert score(day, day["Facebook"].to_numpy())["top10"] == 1
    assert score(day, -day["Facebook"].to_numpy())["top10"] == 0


def test_the_model_beats_both_simple_rankings():
    for row in json.loads((MODELS / "accuracy.json").read_text())["results"]:
        assert row["model"]["top10"] > row["publisher"]["top10"]
        if "early" in row:
            assert row["model"]["top10"] > row["early"]["top10"]
