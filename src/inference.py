"""Sample an assistant turn from a native checkpoint."""

import argparse
import hashlib
import sys
from pathlib import Path

import torch

from boku2.model.config import ModelConfig
from boku2.model.qwen3 import Boku2
from boku2.tokenizer.train_bpe import BokuTokenizer, format_prompt


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_policy(checkpoint, tokenizer_path, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    tokenizer = BokuTokenizer.load(tokenizer_path)
    config = ModelConfig(**state["config"])
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("Checkpoint and tokenizer vocabulary sizes differ")
    tokenizer_file = Path(tokenizer_path)
    if tokenizer_file.is_dir():
        tokenizer_file = tokenizer_file / "tokenizer.json"
    fingerprint = file_sha256(tokenizer_file)
    if state.get("tokenizer_sha256", fingerprint) != fingerprint:
        raise ValueError("Tokenizer does not match the checkpoint")
    model = Boku2(config)
    model.load_state_dict(state["model"])
    return model.to(device).eval(), tokenizer


@torch.inference_mode()
def sample(model, tokenizer, prompt, count, max_new_tokens, temperature, generator):
    ids = tokenizer.encode(format_prompt(prompt))
    remaining = model.config.max_position_embeddings - len(ids)
    if remaining < 1:
        raise ValueError("The prompt fills the entire model context")
    inputs = torch.tensor(ids, device=next(model.parameters()).device).expand(count, -1)
    generated = model.generate(
        inputs, max_new_tokens=min(max_new_tokens, remaining),
        eos_token_id=tokenizer.eos_id, temperature=temperature, generator=generator,
    )
    completions = []
    for row in generated.tolist():
        if tokenizer.eos_id in row:
            row = row[:row.index(tokenizer.eos_id)]
        completions.append(tokenizer.decode(row))
    return completions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--prompt-file", type=Path, help="UTF-8 Rust spec (default: stdin)")
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.temperature < 0:
        parser.error("max-new-tokens must be positive and temperature nonnegative")
    prompt = (args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else sys.stdin.read()).strip()
    if not prompt:
        parser.error("Provide an English doc comment and Rust signature")
    model, tokenizer = load_policy(args.checkpoint, args.tokenizer, args.device)
    rng = torch.Generator(device=args.device).manual_seed(args.seed)
    print(sample(model, tokenizer, prompt, 1, args.max_new_tokens, args.temperature, rng)[0])


if __name__ == "__main__":
    main()
