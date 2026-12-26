#!/bin/bash
# Stops everything News Ranking is running (the app and any training) and frees its memory.
# Only touches programs started from this folder. No files are deleted.
cd "$(dirname "$0")" || exit 1
ROOT="$(pwd -P)"
PIDS=""
for PID in $( { lsof -nP -t -iTCP:8785 -sTCP:LISTEN; pgrep -f "[Pp]ython[^ ]* (-[A-Z] )*(-m (uvicorn app\.main:app|ml\.))"; } 2>/dev/null | sort -un); do
  DIR="$(lsof -a -p "$PID" -d cwd -Fn 2>/dev/null | sed -n 's/^n//p')"
  if [ "$DIR" = "$ROOT" ]; then PIDS="$PIDS $PID"; fi
done
[ -n "$PIDS" ] || { echo "News Ranking is not running."; exit 0; }
# Ask politely, never force.
kill $PIDS 2>/dev/null
for _ in $(seq 30); do
  kill -0 $PIDS 2>/dev/null || { echo "News Ranking is stopped."; exit 0; }
  sleep 0.5
done
echo "Still running after 15 seconds:$PIDS"
exit 1
