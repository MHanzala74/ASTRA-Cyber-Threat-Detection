#!/usr/bin/env bash
# Checkpoints (commit + push + verify) every 10 minutes while any pipeline stage or DL job is running.
# usage: GH_TOKEN=... scripts/watcher.sh   (the token is read from the environment, never written anywhere)
cd "$(dirname "$0")/.."
while true; do
  if pgrep -f "scripts/run_stage.py|dl_jax.py|astra_stage" > /dev/null; then
    scripts/checkpoint.sh watcher "Automatic checkpoint (stage running)" >> /home/claude/work/watcher.log 2>&1
    sleep 600
  else
    sleep 60
    pgrep -f "scripts/run_stage.py|dl_jax.py" > /dev/null || { scripts/checkpoint.sh watcher_idle "Automatic checkpoint (no stage running)" >> /home/claude/work/watcher.log 2>&1; break; }
  fi
done
