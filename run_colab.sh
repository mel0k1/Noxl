#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

DATA="${NOXL_DATA:-data/mix_ru_en.txt}"
OUT_DIR="${NOXL_OUT_DIR:-runs/colab}"
STEPS="${NOXL_STEPS:-2000}"
VOCAB="${NOXL_VOCAB:-16384}"
DATA_MB="${NOXL_DATA_MB:-1500}"

mkdir -p "$OUT_DIR" "$(dirname "$DATA")"
python -c "import datasets, tokenizers, safetensors, matplotlib" 2>/dev/null \
  || pip install -q tokenizers datasets safetensors matplotlib

if [ ! -s "$DATA" ]; then
  python scripts/build_dataset.py --out "$DATA" --target-mb "$DATA_MB"
fi

TOKENIZER="${NOXL_TOKENIZER:-$OUT_DIR/tokenizer.json}"
if [ ! -s "$TOKENIZER" ]; then
  python scripts/prepare_tokenizer.py --data "$DATA" --vocab-size "$VOCAB" --out "$TOKENIZER"
fi

python scripts/train_corpus.py \
  --data "$DATA" \
  --tokenizer "$TOKENIZER" \
  --steps "$STEPS" \
  --out-dir "$OUT_DIR" \
  --asset-dir "$OUT_DIR" \
  --save-every 250 \
  --schedule "${NOXL_SCHEDULE:-ssd3,kda,ssd3,rwkv7,ssd3,gd2}" \
  --d-model "${NOXL_D_MODEL:-384}" \
  --n-layers "${NOXL_N_LAYERS:-11}" \
  --d-state "${NOXL_D_STATE:-64}" \
  --n-groups "${NOXL_N_GROUPS:-4}" \
  --ffn-mult "${NOXL_FFN_MULT:-2.0}" \
  --n-experts "${NOXL_N_EXPERTS:-4}" \
  --seq-len "${NOXL_SEQ:-512}" \
  --batch-size "${NOXL_BATCH:-32}" \
  --micro-batch "${NOXL_MICRO_BATCH:-4}" \
  --grad-accum "${NOXL_GRAD_ACCUM:-8}" \
  --lr "${NOXL_LR:-0.0015}" \
  --warmup "${NOXL_WARMUP:-200}" \
  --precision "${NOXL_PRECISION:-auto}" \
  --chunk-size "${NOXL_CHUNK:-32}" \
  --resume ${NOXL_TRAIN_ARGS:-}
