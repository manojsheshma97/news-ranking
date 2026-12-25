"""Makes data/articles.csv.gz from the original UCI files. Only needed once; the result is in the repo.

    .venv/bin/python -m ml.prepare "path/to/folder with News_Final.csv and Facebook_*.csv"
"""
import sys
from pathlib import Path

import pandas as pd

OUT = Path(__file__).parent.parent / "data" / "articles.csv.gz"
TOPICS = ["economy", "microsoft", "obama", "palestine"]
# The files count shares every 20 minutes. These are the slices kept, named by minutes after publishing.
SLICES = {"m20": "TS1", "m40": "TS2", "m60": "TS3", "m120": "TS6", "m180": "TS9", "m240": "TS12", "m360": "TS18", "m480": "TS24"}


def prepare(folder: Path) -> pd.DataFrame:
    news = next(p for p in (folder / "News_Final.csv", folder / "News_Finalfb.csv") if p.exists())
    articles = pd.read_csv(news, usecols=["IDLink", "Title", "Source", "Topic", "PublishDate", "Facebook"])
    shares = pd.concat(pd.read_csv(folder / f"Facebook_{topic.title()}.csv", usecols=["IDLink", *SLICES.values()])
                       for topic in TOPICS)
    shares = shares.drop_duplicates("IDLink").rename(columns={v: k for k, v in SLICES.items()})
    table = articles.merge(shares, on="IDLink")
    table["PublishDate"] = pd.to_datetime(table["PublishDate"])
    table = table[(table["Facebook"] >= 0) & (table["PublishDate"] >= "2015-11-01")]  # -1 means it was not measured
    table = table.drop_duplicates("IDLink").sort_values(["PublishDate", "IDLink"])
    table["IDLink"] = table["IDLink"].astype(int)
    return table


if __name__ == "__main__":
    result = prepare(Path(sys.argv[1]))
    OUT.parent.mkdir(exist_ok=True)
    result.to_csv(OUT, index=False)
    print(f"{len(result):,} articles, {OUT.stat().st_size / 1e6:.1f} MB")
