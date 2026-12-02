#!/usr/bin/env bash
set -euo pipefail

python_bin=${PYTHON:-python}
run=${1:-runs/baseline}
count=${TRAIN_PROBLEMS:-50000}
eval_count=${EVAL_PROBLEMS:-100}
model=${MODEL_CONFIG:-configs/model_120m.yaml}
mkdir -p "$run"

"$python_bin" -m boku2.data.generator --split train --seed 1234 --count "$count" \
  --output "$run/train.jsonl" > "$run/data-summary.json"
"$python_bin" -m boku2.tokenizer.train_bpe "$run/train.jsonl" "$run/tokenizer" --vocab-size 16384
"$python_bin" -m boku2.train.sft --config configs/sft_coldstart.yaml --model-config "$model" \
  --data "$run/train.jsonl" --tokenizer "$run/tokenizer" --output "$run/sft"

evaluate() {
  "$python_bin" -m boku2.train.eval run --tokenizer "$run/tokenizer" \
    --problems "$eval_count" --samples 8 "$@"
}
evaluate --checkpoint "$run/sft/last.pt" --levels 1 2 --split val --seed 42 --output "$run/gate.json"
evaluate --checkpoint "$run/sft/last.pt" --levels 1 2 3 4 --split test --seed 43 --output "$run/test-sft.json"
"$python_bin" -m boku2.train.rlvr --config configs/rlvr_grpo.yaml --sft "$run/sft/last.pt" \
  --gate "$run/gate.json" --tokenizer "$run/tokenizer" --output "$run/rlvr"
evaluate --checkpoint "$run/rlvr/last.pt" --levels 1 2 3 4 --split test --seed 43 --output "$run/test-rlvr.json"
"$python_bin" -m boku2.train.eval compare "$run/test-sft.json" "$run/test-rlvr.json" \
  --output "$run/comparison.json"
bash scripts/export_gguf.sh "$run/rlvr/last.pt" "$run/tokenizer" "$run/export"
