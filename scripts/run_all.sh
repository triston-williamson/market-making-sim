#!/usr/bin/env bash
# Reproduce every number in results/RESULTS.md from the raw recordings.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src

python -m pytest -q
for sym in BTC/USD ETH/USD; do
  python -m mmsim.experiment --symbol "$sym" --data data/raw --out results
done
for sym in SOL/USD LINK/USD XRP/USD; do
  python -m mmsim.experiment --symbol "$sym" --data data/raw_alt --out results
done
python -m mmsim.report --results results
