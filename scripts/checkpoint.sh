#!/usr/bin/env bash
# usage: GH_TOKEN=... scripts/checkpoint.sh <stage> "<commit message>"
# Writes results/status.json, commits, pushes the local branch to wip/honest-evaluation-v2 and verifies the remote head.
set -e
cd "$(dirname "$0")/.."
STAGE="$1"; MSG="$2"
printf '{"stage": "%s", "finished_utc": "%s"}\n' "$STAGE" "$(date -u +%FT%TZ)" > results/status.json
git add results src scripts docs tests notebooks models/*.md 2>/dev/null || git add results src scripts docs tests notebooks
git commit -q -m "$MSG" || true
git push -q "https://x-access-token:${GH_TOKEN}@github.com/MHanzala74/ASTRA-Cyber-Threat-Detection.git" HEAD:wip/honest-evaluation-v2 2>&1 | sed "s/${GH_TOKEN}/<TOKEN>/g" | tail -1
echo "local : $(git rev-parse HEAD)"
echo "remote: $(git ls-remote origin wip/honest-evaluation-v2)"
