#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}."

DATA="${NOXL_DATA:-data/mix_ru_en.txt}"
OUT_DIR="${NOXL_OUT_DIR:-runs/saturn}"
STEPS="${NOXL_STEPS:-20000}"
VOCAB="${NOXL_VOCAB:-16384}"
DATA_MB="${NOXL_DATA_MB:-1500}"
CKPT_REPO="${NOXL_HF_CKPT_REPO:-mel0k1/Noxl-runs}"
DATA_REPO="${NOXL_HF_DATA_REPO:-mel0k1/Noxl-data}"

mkdir -p "$OUT_DIR" "$(dirname "$DATA")"
python -c "import datasets, tokenizers, safetensors, matplotlib, huggingface_hub" 2>/dev/null \
  || pip install -q tokenizers datasets safetensors matplotlib huggingface_hub
python -c "import torch" 2>/dev/null || pip install -q torch

if [ "${NOXL_TESTS:-0}" = "1" ]; then
  python -m pytest -q tests
fi

if [ ! -s "$DATA" ]; then
  python scripts/fetch_dataset.py --out "$DATA" --repo "$DATA_REPO" --target-mb "$DATA_MB"
fi

# committed 16k tokenizer keeps vocab ids aligned with assets/emb_init.npz;
# rebuilding from raw corpus would produce a different vocab and break warm-start
TOKENIZER="${NOXL_TOKENIZER:-}"
if [ -z "$TOKENIZER" ]; then
  if [ -s assets/tokenizer_ru_en_16k.json ]; then
    TOKENIZER="assets/tokenizer_ru_en_16k.json"
  else
    TOKENIZER="$OUT_DIR/tokenizer.json"
    python scripts/prepare_tokenizer.py --data "$DATA" --vocab-size "$VOCAB" --out "$TOKENIZER"
  fi
fi

PUSH_PID=""
if [ -n "${HF_TOKEN:-}" ]; then
  python scripts/fetch_checkpoint.py --dir "$OUT_DIR" --repo "$CKPT_REPO" || true
  python scripts/push_hf.py --dir "$OUT_DIR" --repo "$CKPT_REPO" --watch --interval 1800 --stop-at "$STEPS" &
  PUSH_PID=$!
fi
trap '[ -n "$PUSH_PID" ] && kill "$PUSH_PID" 2>/dev/null || true' EXIT

INIT_ARGS=""
if [ -s assets/emb_init.npz ]; then
  INIT_ARGS="--init-embedding assets/emb_init.npz"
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
  --n-layers "${NOXL_N_LAYERS:-6}" \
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
  --resume $INIT_ARGS ${NOXL_TRAIN_ARGS:-}

if [ -n "${HF_TOKEN:-}" ]; then
  python scripts/push_hf.py --dir "$OUT_DIR" --repo "$CKPT_REPO" || true
fi
