#!/usr/bin/env bash
# Starts VoiceMood on port 5000 (safe to run repeatedly). Used by the Codespace on start/attach.
cd "$(dirname "$0")"
PORT="${PORT:-5000}"

if ! curl -sf "localhost:$PORT/health" >/dev/null; then
  # Reinstall only if a dependency is missing (e.g. postCreateCommand was interrupted).
  python -c "import flask, librosa, onnxruntime, soundfile" 2>/dev/null \
    || pip install -q -r requirements.txt
  PORT="$PORT" setsid nohup python app.py > app.log 2>&1 < /dev/null &
  # Model warm-up takes a few seconds; wait so failures show up here instead of silently.
  for _ in $(seq 1 60); do
    curl -sf "localhost:$PORT/health" >/dev/null && break
    sleep 1
  done
fi

if curl -sf "localhost:$PORT/health" >/dev/null; then
  echo "App running on port $PORT"
else
  echo "App failed to start. Last log lines:"; tail -n 20 app.log
  exit 1
fi

# "visibility" in devcontainer.json is ignored, so make the forwarded port public here (best effort).
if [ -n "$CODESPACE_NAME" ] && command -v gh >/dev/null 2>&1; then
  gh codespace ports visibility "$PORT:public" -c "$CODESPACE_NAME" >/dev/null 2>&1 || true
fi
