#!/usr/bin/env bash
set -euo pipefail

if (( $# != 3 )); then
  echo "Usage: bash scripts/export_gguf.sh CHECKPOINT TOKENIZER OUTPUT_DIRECTORY" >&2
  exit 2
fi
python_bin=${PYTHON:-python}
llama_dir=${BOKU2_LLAMA_DIR:-third_party/llama.cpp}
quantize=${BOKU2_LLAMA_BUILD:-$llama_dir/build}/bin/llama-quantize
if [[ ! -x "$quantize" ]]; then
  echo "Build the pinned llama-quantize target before exporting." >&2
  exit 1
fi

dest=$3
"$python_bin" -m boku2.export.hf_export "$1" "$2" "$dest/hf" --dtype float32
for dtype in f32 bf16; do
  "$python_bin" -m boku2.export.to_gguf "$dest/hf" "$dest/boku2-$dtype.gguf" \
    --llama-dir "$llama_dir" --outtype "$dtype"
done
for dtype in Q8_0 Q4_K_M; do
  "$quantize" "$dest/boku2-bf16.gguf" "$dest/boku2-$dtype.gguf" "$dtype"
done
