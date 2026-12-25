"""Turns articles into numbers for the model. Used by training and by the app, so both always agree."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

TOPICS = ["economy", "microsoft", "obama", "palestine"]
MINUTES = [20, 40, 60, 120, 180, 240, 360, 480]
HOURS = [0, 1, 2, 4, 8]  # how long after publishing the ranking is made
PRIOR = 10  # a source with few articles is pulled towards the average


def log_shares(articles: pd.DataFrame) -> np.ndarray:
    return np.log1p(articles["Facebook"].to_numpy(dtype=float))


class Source:
    """How well a news source usually does."""

    def fit(self, sources: pd.Series, y: np.ndarray) -> "Source":
        grouped = pd.Series(y, index=sources.fillna("").to_numpy()).groupby(level=0).agg(["sum", "count"])
        self.average = float(np.mean(y))
        self.scores = ((grouped["sum"] + self.average * PRIOR) / (grouped["count"] + PRIOR)).to_dict()
        self.counts = grouped["count"].to_dict()
        return self

    def predict(self, sources: pd.Series) -> np.ndarray:
        return sources.fillna("").map(self.scores).fillna(self.average).to_numpy()

    def seen(self, sources: pd.Series) -> np.ndarray:
        return np.log1p(sources.fillna("").map(self.counts).fillna(0).to_numpy())


class Words:
    """How well the words in a headline usually do."""

    def fit(self, titles: pd.Series, y: np.ndarray) -> "Words":
        self.vectors = TfidfVectorizer(min_df=5, ngram_range=(1, 2), sublinear_tf=True)
        self.model = Ridge(5).fit(self.vectors.fit_transform(titles), y)
        return self

    def predict(self, titles: pd.Series) -> np.ndarray:
        return self.model.predict(self.vectors.transform(titles))


class Features:
    def fit_transform(self, articles: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        """Training rows get source and word scores learned from other rows, never from their own result."""
        source, words = np.zeros(len(articles)), np.zeros(len(articles))
        for learn, score in KFold(5, shuffle=True, random_state=1).split(articles):
            known, new = articles.iloc[learn], articles.iloc[score]
            source[score] = Source().fit(known["Source"], y[learn]).predict(new["Source"])
            words[score] = Words().fit(known["Title"], y[learn]).predict(new["Title"])
        self.source = Source().fit(articles["Source"], y)
        self.words = Words().fit(articles["Title"], y)
        return self._table(articles, source, words)

    def transform(self, articles: pd.DataFrame) -> pd.DataFrame:
        return self._table(articles, self.source.predict(articles["Source"]), self.words.predict(articles["Title"]))

    def _table(self, articles: pd.DataFrame, source: np.ndarray, words: np.ndarray) -> pd.DataFrame:
        title, when = articles["Title"], articles["PublishDate"].dt
        table = pd.DataFrame({
            "topic": articles["Topic"].map(TOPICS.index),
            "hour": when.hour, "weekday": when.dayofweek,
            "letters": title.str.len(), "word_count": title.str.split().str.len(),
            "question": title.str.contains("?", regex=False).astype(int),
            "number": title.str.contains(r"\d").astype(int),
        })
        table["source"], table["source_seen"], table["words"] = source, self.source.seen(articles["Source"]), words
        for minutes in MINUTES:
            if f"m{minutes}" in articles:
                early = articles[f"m{minutes}"]
                table[f"m{minutes}"] = np.log1p(early.where(early >= 0))  # -1 means not picked up yet
        return table


def columns(hours: int) -> list:
    """The columns a ranking made this many hours after publishing may use. Nothing from later."""
    basic = ["topic", "hour", "weekday", "letters", "word_count", "question", "number", "source", "source_seen", "words"]
    return basic + [f"m{m}" for m in MINUTES if m <= hours * 60]
