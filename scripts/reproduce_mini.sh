#!/usr/bin/env bash
# Reproduce the experiment documented in reports/mini from a fresh output directory.
set -euo pipefail
run=${1:-runs/mini-reproduction}
python_bin=${PYTHON:-python}
llama_dir=${BOKU2_LLAMA_DIR:-third_party/llama.cpp}
llama_build=${BOKU2_LLAMA_BUILD:-$llama_dir/build}
export OMP_NUM_THREADS=2
mkdir -p "$run"

"$python_bin" -m boku2.data.generator --count 8192 --seed 1234 --output "$run/train.jsonl" > "$run/data-summary.json"
"$python_bin" -m boku2.tokenizer.train_bpe "$run/train.jsonl" "$run/tokenizer" --vocab-size 1024
"$python_bin" -m boku2.train.sft --model-config configs/model_mini.yaml --data "$run/train.jsonl" \
  --tokenizer "$run/tokenizer" --output "$run/sft" --steps 1800 --batch-size 32 --grad-accum 1 \
  --lr 0.0015 --seed 1234 --max-level 2 --no-curriculum --save-every 300

evaluate() {
  OMP_NUM_THREADS=1 "$python_bin" -m boku2.train.eval run --tokenizer "$run/tokenizer" \
    --samples 8 --batch-size 8 --max-new-tokens 200 --temperature 0.8 --device cpu --workers 6 "$@"
}
evaluate --checkpoint "$run/sft/last.pt" --levels 1 2 --split val --problems 32 --seed 42 --output "$run/val.json"
evaluate_test() {
  evaluate --checkpoint "$run/$1/last.pt" --levels 1 2 3 4 --split test --problems 40 --seed 43 --output "$run/test-$1.json"
}
evaluate_test sft
"$python_bin" -m boku2.train.rlvr --sft "$run/sft/last.pt" --gate "$run/val.json" --tokenizer "$run/tokenizer" \
  --output "$run/rlvr" --steps 12 --group-size 8 --groups-per-step 2 --max-attempts 32 --max-new-tokens 200 \
  --max-level 4 --temperature 1.0 --workers 6 --device cpu --micro-batch 4 --save-every 4 --lr 0.00003 --seed 3123
evaluate_test rlvr
"$python_bin" -m boku2.train.eval compare "$run/test-sft.json" "$run/test-rlvr.json" --output "$run/comparison.json"
bash scripts/export_gguf.sh "$run/rlvr/last.pt" "$run/tokenizer" "$run/final"
"$python_bin" -m boku2.export.parity "$run/rlvr/last.pt" "$run/tokenizer" "$run/final/boku2-f32.gguf" \
  --index 0 --level 1 --seed 42 --max-new-tokens 128 > "$run/parity-rlvr.json"
"$python_bin" -m boku2.train.quant_eval --export "$run/final" --server "$llama_build/bin/llama-server" \
  --problems 16 --seed 42 --max-new-tokens 192 --threads 2 --output "$run/quantization-final.json"
