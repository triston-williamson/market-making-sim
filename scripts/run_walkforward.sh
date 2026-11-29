#!/usr/bin/env bash
# Walk-forward evaluation over the multi-day recording in data/long.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
python -m mmsim.walkforward --data data/long --train-hours 4 --test-hours 24 \
    --out results/walkforward "$@"
python -m mmsim.walkforward_report --results results/walkforward
