#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
DATA="${NOXL_DATA:-data/tinystories.txt}"
OUT_DIR="${NOXL_OUT_DIR:-runs/colab}"
STEPS="${NOXL_STEPS:-2000}"
EXTRA_ARGS="${NOXL_TRAIN_ARGS:-}"
mkdir -p "$OUT_DIR" "$(dirname "$DATA")"
if [ ! -s "$DATA" ]; then
  python scripts/fetch_tinystories.py --out "$DATA" --target-mb "${NOXL_DATA_MB:-20}"
fi
python scripts/train_corpus.py --data "$DATA" --steps "$STEPS" --out-dir "$OUT_DIR" --asset-dir "$OUT_DIR" --resume $EXTRA_ARGS
