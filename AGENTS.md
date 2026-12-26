# News Ranking: notes for AI coding agents

Ranks 2016 news articles by expected Facebook shares. FastAPI, scikit-learn and one HTML page. Runs only on this computer. See README.md.

## Commands
```bash
./start.sh --no-open                 # http://127.0.0.1:8785; ./stop.sh also stops training
.venv/bin/python -m pytest -q        # tests, no network; needs trained models
.venv/bin/python -m ml.train         # about 10 seconds, writes models/
.venv/bin/python -m ml.compare       # about a minute, after training; writes models/experiments.json
```

## Where things are
- `data/articles.csv.gz`: the data, committed. `ml/prepare.py` made it from the original UCI files
- `ml/features.py`: features, used by both training and the app. `ml/train.py`: training, testing, saving
- `app/ranking.py`: rankings and headline scores. `app/main.py`: API. `static/index.html`: rankings; `static/developer.html`: results and design; both use `static/style.css`
- `ml/compare.py`: models and inputs compared on past months. `docs/draw_architecture.py`: draws `static/architecture*.svg`
- `models/`: made by training. Only `accuracy.json` and `experiments.json` are committed

## Rules
- Test on later dates than training, with two days between them. Never a random split.
- A ranking made after N hours may use only share counts up to N hours. A test checks this.
- Always report the two simple rankings beside the model.
- After retraining, run `ml.compare` and update the numbers in README.md. Choose models with `ml.compare`, never by the final test. The page reads `models/accuracy.json`.
- Keep the data credit (CC BY 4.0) in the README and on the page.
- The college originals held live API keys and classmates' names. Never copy files from them here.
- Support Python 3.9: `Optional[X]`, not `X | None`.
- Design: Apple style (system font, Apple greys, one teal accent, 44px targets, light and dark). Colours are variables at the top of `static/style.css`; the chart's three were checked for colour blindness.
