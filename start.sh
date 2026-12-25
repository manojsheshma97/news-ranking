#!/bin/sh
# Sets up and starts News Ranking at http://127.0.0.1:8785
cd "$(dirname "$0")" || exit 1
[ -d .venv ] || { python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt; } || exit 1
[ -f models/headline.joblib ] || { echo "Training the models, about 20 seconds"; .venv/bin/python -m ml.train; } || exit 1
[ "$1" = "--no-open" ] || (sleep 4; open http://127.0.0.1:8785) &
exec .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8785 --log-level warning
