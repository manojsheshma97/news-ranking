# News Ranking

Predicts which news articles will be shared most, soon after they are published, and checks every pick against what really happened.

It started as a final-year college project (2020, a team of three) that ranked news by its expected popularity. This is a new version, written from scratch, with a fair test and a page to explore the results.

## Start
```bash
./start.sh
./stop.sh     # stops the app and any training, and frees the memory
```
Opens http://127.0.0.1:8785. Needs Python 3.9 or newer. The first start installs the libraries and trains the models, which takes a minute or two.

## Test
```bash
.venv/bin/python -m pytest -q
```

## What it does
- **Developer page:** results, every model compared, architecture and research, at http://127.0.0.1:8785/developer.
- **Daily ranking:** choose a topic, a day and how long after publishing to rank (at once, 1, 2, 4 or 8 hours). The page shows the model's ten picks and which were in the real top ten.
- **Try a headline:** scores a headline from its words, publisher and topic.

## How good is it?
The model learned from 64,021 articles published before May 2016 and was tested on 159 daily lists from May to July 2016. The number is the share of the real top ten it found.

| Time since publishing | This model | Publisher average only | Early shares only |
|---|---|---|---|
| At once | 48% | 45% | none yet |
| 1 hour | 52% | 45% | 28% |
| 2 hours | 54% | 45% | 32% |
| 4 hours | 58% | 45% | 42% |
| 8 hours | 67% | 45% | 57% |

On three earlier months, gradient boosting (55.7%) was level with extra trees (55.5%) and a little ahead of a neural network (54.8%). With no model, the publisher average found 44.9%.

Before anyone has shared an article, the publisher tells you most of what can be known, and the model adds only a little. Its real value is joining the publisher, the words and the first few hours of shares.

## What changed from the college version
| Then | Now |
|---|---|
| 842 rows about 530 popular articles | 81,634 articles, popular or not |
| Random split, so 54% of test rows were about an article already seen in training | Trained on earlier dates, tested on later ones, two days apart |
| Reported how close the share count was (R² about 0.46) | Reports whether the ranking is right, next to two simple rankings |
| Notebooks on Google Colab | One command to train, one to start |

## How it works
![Architecture](static/architecture.svg)

1. `ml/features.py` turns each article into numbers: topic, time, headline length, how its publisher and its words usually do, and shares so far.
2. `ml/train.py` trains one gradient boosting model per waiting time. Publisher and word scores for training rows come from other rows, so no article is scored using its own result.
3. `ml/compare.py` compares kinds of model and groups of inputs on February to April 2016, apart from the final test.
4. `app/` serves the rankings, `static/` holds the two pages.

## Limits
- Four topics (economy, Microsoft, Obama, Palestine) from November 2015 to July 2016. Scores do not apply to today's news.
- Early shares were counted every 20 minutes, and many articles had none recorded in the first hours.

## Data
Moniz, N. and Torgo, L. (2018). *News Popularity in Multiple Social Media Platforms*. UCI Machine Learning Repository. https://doi.org/10.24432/C5H029. Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `data/articles.csv.gz` is a smaller copy: Facebook only, eight of the time slices, and articles without a final count removed.
