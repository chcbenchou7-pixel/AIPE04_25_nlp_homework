#!/usr/bin/env bash
set -euo pipefail

# 法律科普 LoRA 微調（Apple Silicon / MLX）
# 先執行：
#   python -m legal_assistant.build_persona_data --mode template
#   python -m legal_assistant.prepare_data
# 並確認基礎模型已下載到 models/Qwen3.5-4B-4bit-text-mlx

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MODEL="models/Qwen3.5-4B-4bit-text-mlx"
DATA="data/legal"
OUT="outputs/legal_lora"

python -m mlx_lm.lora \
  --model "$MODEL" \
  --train \
  --data "$DATA" \
  --adapter-path "$OUT" \
  --num-layers 16 \
  --batch-size 1 \
  --iters 300 \
  --learning-rate 1e-5 \
  --mask-prompt \
  --max-seq-length 1024 \
  --grad-checkpoint \
  --steps-per-eval 50 \
  --save-every 100

echo "Done. Adapter: $OUT/adapters.safetensors"
