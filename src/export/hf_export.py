"""Write native Boku2 weights and tokenizer as a stock Hugging Face Qwen3 checkpoint."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from boku2.inference import load_policy


def export_hf(model, tokenizer, output, dtype=torch.float32):
    if model.config.vocab_size != tokenizer.vocab_size:
        raise ValueError("tokenizer and embedding vocabulary sizes differ")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    config = {
        **asdict(model.config), "model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"],
        "hidden_act": "silu", "attention_bias": False, "attention_dropout": 0.0,
        "use_sliding_window": False, "sliding_window": None, "tie_word_embeddings": True,
        "torch_dtype": str(dtype).removeprefix("torch."), "bos_token_id": None,
        "eos_token_id": tokenizer.eos_id, "pad_token_id": tokenizer.pad_id,
    }
    generation = {k: config[k] for k in ("eos_token_id", "pad_token_id", "bos_token_id")}
    for filename, data in [("config.json", config), ("generation_config.json", generation)]:
        (output / filename).write_text(json.dumps(data, indent=2), encoding="utf-8")
    # HF re-ties the output projection after loading. safetensors stores its weights once.
    weights = {
        name: value.detach().to(device="cpu", dtype=dtype).contiguous()
        for name, value in model.state_dict().items() if name != "lm_head.weight"
    }
    save_file(weights, str(output / "model.safetensors"), metadata={"format": "pt"})
    tokenizer.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="bfloat16")
    args = parser.parse_args()
    model, tokenizer = load_policy(args.checkpoint, args.tokenizer, "cpu")
    export_hf(model, tokenizer, args.output, getattr(torch, args.dtype))


if __name__ == "__main__":
    main()
