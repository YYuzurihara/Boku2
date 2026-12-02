"""Convert a Boku2 HF checkpoint with the pinned llama.cpp converter."""

import argparse
import importlib.util
import json
from pathlib import Path

import torch

from boku2.tokenizer.train_bpe import _backend


def export_gguf(hf_dir, output, llama_dir="third_party/llama.cpp", outtype="f32"):
    hf_dir, output = Path(hf_dir), Path(output)
    config = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    if config["architectures"] != ["Qwen3ForCausalLM"]:
        raise ValueError("expected a Qwen3ForCausalLM checkpoint")
    tokenizer = json.loads((hf_dir / "tokenizer.json").read_text(encoding="utf-8"))
    expected = json.loads(_backend().to_str())
    if any(tokenizer[k] != expected[k] for k in ("pre_tokenizer", "decoder", "normalizer")):
        raise ValueError("tokenizer rules do not match llama.cpp's qwen2 pre-tokenizer")

    script = Path(llama_dir).resolve() / "convert_hf_to_gguf.py"
    if not script.is_file():
        raise FileNotFoundError(f"{script} missing; run git submodule update --init")
    spec = importlib.util.spec_from_file_location("boku2_llama_converter", script)
    converter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(converter)

    class BokuQwen3Converter(converter.Qwen3Model):
        model_arch = converter.Qwen3Model.model_arch

        def get_vocab_base_pre(self, tokenizer):
            # The upstream vocabulary hash is necessarily new for a locally learned BPE.
            return "qwen2"

    types = converter.gguf.LlamaFileType
    ftype = {"f32": types.ALL_F32, "bf16": types.MOSTLY_BF16, "q8_0": types.MOSTLY_Q8_0}[outtype]
    output.parent.mkdir(parents=True, exist_ok=True)
    # Use the exported config verbatim: newer HF versions move rope_theta inside rope_parameters.
    with torch.inference_mode():
        BokuQwen3Converter(hf_dir, ftype, output, hparams=config).write()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hf_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--llama-dir", type=Path, default=Path("third_party/llama.cpp"))
    parser.add_argument("--outtype", choices=["f32", "bf16", "q8_0"], default="f32")
    args = parser.parse_args()
    export_gguf(args.hf_dir, args.output, args.llama_dir, args.outtype)


if __name__ == "__main__":
    main()
