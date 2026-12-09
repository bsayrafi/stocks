#!/bin/bash
# Wrapper for launchd: sets a real cwd/env (launchd gives neither) and logs output.
# Runs leaders/streak_alert.py after the US close; NTFY_TOPIC comes from .env.
cd "$(dirname "$0")"
mkdir -p live
./.venv/bin/python3 run_streak_alert.py >> live/streak_alert.log 2>&1
