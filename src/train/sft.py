"""Cold-start assistant-only SFT on procedurally generated Rust tasks."""

from argparse import BooleanOptionalAction
from dataclasses import fields
import json
import math
from pathlib import Path
import random

import torch.nn.functional as F
import yaml

from boku2.data.dataset import ProblemPool, packed_batch, shifted_batch
from boku2.model.config import ModelConfig
from boku2.model.qwen3 import Boku2
from boku2.tokenizer.train_bpe import format_completion, format_prompt
from .training import (
    TrainingLog, autocast, common_parser, load_state, load_tokenizer,
    make_model, make_optimizer, optimizer_step, parse_config, restore, save_state,
    setup, validate_common,
)


def learning_rate(step, steps, peak, warmup_fraction=0.05, floor_ratio=0.1):
    warmup = math.ceil(steps * warmup_fraction)
    if step <= warmup:
        return peak * step / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return peak * (floor_ratio + (1 - floor_ratio) * (1 + math.cos(math.pi * progress)) / 2)


def model_config(path, preset, vocab_size):
    if path is None:
        return ModelConfig.preset(preset, vocab_size=vocab_size)
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    keys = {field.name for field in fields(ModelConfig)}
    fixed = dict(model_type="qwen3", hidden_act="silu", tie_word_embeddings=True,
                 attention_bias=False, use_sliding_window=False)
    if set(config) - keys - fixed.keys() - {"architectures", "torch_dtype"}:
        raise ValueError("model config has an unrecognized field")
    if any(key in config and config[key] != value for key, value in fixed.items()):
        raise ValueError("model config requests an incompatible Qwen3 architecture")
    if config.get("vocab_size", vocab_size) != vocab_size:
        raise ValueError("model config and tokenizer vocabulary sizes differ")
    return ModelConfig(**({key: value for key, value in config.items() if key in keys}
                          | {"vocab_size": vocab_size}))


def load_traces(path):
    if path is None:
        return []
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "train" or row.get("success") is not True:
                raise ValueError("Tier 2 rows must be verified train-split completions")
            rows.append(row)
    if not rows:
        raise ValueError("empty Tier 2 dataset")
    return rows


def sample_row(pool, traces, fraction, level, tokenizer, context):
    if traces and random.random() < fraction:
        row = random.choice(traces)
        prompt = row["prompt"]
        response = tokenizer.encode(row["completion"]) + [tokenizer.eos_id]
    else:
        problem = pool.sample(level)
        prompt = problem.prompt
        response = tokenizer.encode(format_completion(problem.reasoning, problem.reference))
    prompt_ids = tokenizer.encode(format_prompt(prompt))
    if len(prompt_ids) + len(response) - 1 > context:
        raise ValueError(f"sample exceeds model context of {context}; use a larger context or shorter examples")
    return prompt_ids, response


def train(args):
    validate_common(args)
    if min(args.batch_size, args.grad_accum) < 1 or not 1 <= args.max_level <= 4:
        raise ValueError("invalid batch size, gradient accumulation, or maximum level")
    if not (0 <= args.tier2_fraction < 1 and 0 <= args.warmup_fraction <= 1
            and 0 <= args.lr_floor_ratio <= 1):
        raise ValueError("invalid Tier 2 mixture or learning rate schedule")
    if args.init and args.resume:
        raise ValueError("--init starts a new optimizer; choose one of --init and --resume")
    device, bf16 = setup(args)
    tokenizer, tok_hash = load_tokenizer(args.tokenizer)
    state = load_state(args.resume or args.init) if args.resume or args.init else None
    if state is not None:
        if state.get("tokenizer_sha256") != tok_hash:
            raise ValueError("checkpoint and tokenizer do not match")
        model = make_model(state, device)
    else:
        model = Boku2(model_config(args.model_config, args.preset, tokenizer.vocab_size)).to(device)
    optimizer = make_optimizer(model, args)
    start = restore(state, "sft", tok_hash, optimizer, device) if args.resume else 0
    del state
    if start >= args.steps:
        raise ValueError("checkpoint has already reached --steps")
    pool = ProblemPool(args.data, args.examples, args.seed)
    traces = load_traces(args.tier2)
    log = TrainingLog(args, start)
    model.train()
    try:
        for step in range(start + 1, args.steps + 1):
            level = args.max_level
            if args.curriculum:
                # Unlock all levels by halfway, then sample the full distribution.
                progress = (step - 1) / max(1, args.steps - 1)
                level = min(args.max_level, 1 + int(2 * args.max_level * progress))
            rate = learning_rate(step, args.steps, args.lr, args.warmup_fraction, args.lr_floor_ratio)
            for group in optimizer.param_groups:
                group["lr"] = rate
            rows = [sample_row(pool, traces, args.tier2_fraction, level, tokenizer,
                               model.config.max_position_embeddings)
                    for _ in range(args.grad_accum * args.batch_size)]
            target_count = sum(len(response) for _, response in rows)
            loss_sum = 0.0
            for i in range(0, len(rows), args.batch_size):
                batch = rows[i:i+args.batch_size]
                if args.pack:
                    # Limit mask size to the longest example or 256 tokens for short tasks.
                    capacity = min(model.config.max_position_embeddings,
                                   max(256, max(len(p) + len(r) - 1 for p, r in batch)))
                    x, y, mask = packed_batch(batch, tokenizer.pad_id, device, capacity)
                else:
                    x, y = shifted_batch(batch, tokenizer.pad_id, device)
                    mask = None
                with autocast(device, bf16):
                    logits = model(x, attention_mask=mask)
                    summed = F.cross_entropy(logits.flatten(0, 1), y.flatten(),
                                             ignore_index=-100, reduction="sum")
                (summed / target_count).backward()
                loss_sum += summed.item()
                del logits, summed
            norm = optimizer_step(model, optimizer, args.grad_clip)
            log.write(dict(step=step, loss=loss_sum / target_count, lr=rate, grad_norm=norm,
                           assistant_tokens=target_count, max_level=level))
            if step % args.save_every == 0 or step == args.steps:
                save_state(log.directory, "sft", step, model, optimizer, tok_hash, args)
    finally:
        log.close()


def main(argv=None):
    parser = common_parser(__doc__)
    parser.add_argument("--init", type=Path, help="Warm-start a new SFT/RFT run from existing weights.")
    parser.add_argument("--preset", choices=("tiny", "boku2-120m", "boku2-350m"), default="boku2-120m")
    parser.add_argument("--model-config", type=Path, help="Explicit model geometry YAML, overrides --preset on a fresh run.")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup-fraction", type=float, default=0.05)
    parser.add_argument("--lr-floor-ratio", type=float, default=0.1)
    parser.add_argument("--max-level", type=int, default=4)
    parser.add_argument("--curriculum", action=BooleanOptionalAction, default=True)
    parser.add_argument("--pack", action=BooleanOptionalAction, default=False,
                        help="Pack short examples with isolated block-causal attention.")
    parser.add_argument("--tier2", type=Path, help="Verified trace JSONL written by RLVR.")
    parser.add_argument("--tier2-fraction", type=float, default=0.25)
    train(parse_config(parser, argv))


if __name__ == "__main__":
    main()
