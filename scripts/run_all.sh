#!/usr/bin/env bash
# Reproduce all results. DATA_ROOT must contain 1.Train / 2.Validation / 3.Test.
set -euo pipefail
DATA_ROOT=${DATA_ROOT:-/dataset/drone}
CACHE=${CACHE:-cache}
python -m litrf.preprocess --split-root "$DATA_ROOT/3.Test"       --out "$CACHE/test"
python -m litrf.preprocess --split-root "$DATA_ROOT/2.Validation" --out "$CACHE/val"   --per-group 12
python -m litrf.preprocess --split-root "$DATA_ROOT/1.Train"      --out "$CACHE/train" --per-group 64
python -m litrf.train --cache "$CACHE" --out results/baseline  --repr raw
python -m litrf.train --cache "$CACHE" --out results/shiftaug  --repr raw     --shift-aug
python -m litrf.train --cache "$CACHE" --out results/litrf     --repr rownorm --shift-aug
python -m litrf.report --results results
