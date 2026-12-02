#!/usr/bin/env bash
# Train on 2.4B synthetic data tokens and export the completed SFT checkpoint.
set -euo pipefail
run=${1:-runs/120m-2p4b}
python_bin=${PYTHON:-python}
mkdir -p "$run"
exec 9>"$run/training.lock"
if ! flock -n 9; then
  echo "A training job is already using $run." >&2
  exit 1
fi

tokenizer="$run/tokenizer"
if [[ ! -s "$tokenizer/tokenizer.json" || ! -s "$tokenizer/tokenizer_config.json" ]]; then
  "$python_bin" -m boku2.data.generator --split train --seed 1234 --count 8192 \
    --output "$run/bpe-train.jsonl" > "$run/bpe-data-summary.json"
  "$python_bin" -m boku2.tokenizer.train_bpe "$run/bpe-train.jsonl" "$tokenizer" --vocab-size 16384
fi

args=(--config configs/sft_120m_2p4b.yaml --tokenizer "$tokenizer" --output "$run/sft")
if [[ -s "$run/sft/last.pt" ]]; then
  args+=(--resume "$run/sft/last.pt")
fi
"$python_bin" -m boku2.train.sft "${args[@]}"
"$python_bin" -m boku2.export.hf_export "$run/sft/last.pt" "$tokenizer" "$run/hf" --dtype bfloat16
