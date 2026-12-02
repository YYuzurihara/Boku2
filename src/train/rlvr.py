"""Verified group rollouts and token-weighted Dr. GRPO / DAPO updates."""

from argparse import BooleanOptionalAction
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

import torch

from boku2.tokenizer.train_bpe import format_prompt
from boku2.data.dataset import ProblemPool, shifted_batch
from .training import (
    TrainingLog, autocast, check_gate, common_parser, load_state,
    load_tokenizer, make_model, make_optimizer, optimizer_step, parse_config,
    restore, save_state, setup, validate_common,
)
from boku2.verifier.rust_sandbox import verify_batch


@dataclass
class Candidate:
    prompt: list[int]
    response: list[int]
    advantage: float
    old_logp: torch.Tensor | None = None


def centered_rewards(rewards, method="dr-grpo"):
    values = torch.tensor(rewards, dtype=torch.float64)
    centered = values - values.mean()
    if method == "grpo":
        centered /= values.std(unbiased=False).clamp_min(1e-8)
    return centered.tolist()


def clipped_surrogate(logp, old_logp, advantages, low, high):
    ratio = torch.exp(logp - old_logp)
    capped = ratio.clamp(1 - low, 1 + high)
    return -torch.minimum(ratio * advantages, capped * advantages).sum()


def token_scores(model, batch, tokenizer, device, bf16, temperature, entropy=False):
    x, y = shifted_batch([(item.prompt, item.response) for item in batch], tokenizer.pad_id, device)
    with autocast(device, bf16):
        logits = model(x)
    valid = y.ne(-100)
    log_probs = (logits[valid].float() / temperature).log_softmax(dim=-1)
    chosen = log_probs.gather(1, y[valid].unsqueeze(1)).squeeze(1)
    entropy_sum = -(log_probs.exp() * log_probs).sum().item() if entropy else 0.0
    return chosen, entropy_sum


@torch.no_grad()
def sample_group(model, tokenizer, problem, args, device, bf16):
    prefix = tokenizer.encode(format_prompt(problem.prompt))
    limit = min(args.max_new_tokens, model.config.max_position_embeddings - len(prefix))
    if limit < 1:
        raise ValueError("prompt consumes the entire context")
    prompt = torch.tensor(prefix, dtype=torch.long, device=device).expand(args.group_size, -1)
    with autocast(device, bf16):
        generated = model.generate(prompt, max_new_tokens=limit, eos_token_id=tokenizer.eos_id,
                                   temperature=args.temperature, top_p=1.0, compile_decode=args.compile_decode)
    responses, texts = [], []
    for ids in generated.tolist():
        if tokenizer.eos_id in ids:
            end = ids.index(tokenizer.eos_id)
            responses.append(ids[:end+1])
            texts.append(tokenizer.decode(ids[:end]))
        else:
            responses.append(ids)
            texts.append(tokenizer.decode(ids))
    return prefix, responses, texts


class VerifiedTraces:
    def __init__(self, path):
        self.path = path
        self.seen = set()
        self.pending = []
        if path.exists():
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    self.seen.add(json.loads(line)["trace_hash"])

    def add(self, problem, text):
        fingerprint = hashlib.sha256((problem.prompt + "\0" + text).encode()).hexdigest()
        if fingerprint in self.seen:
            return False
        row = dict(trace_hash=fingerprint, split=problem.split, id=problem.id, level=problem.level,
                   template=problem.template, prompt=problem.prompt, completion=text, success=True)
        self.pending.append(row)
        self.seen.add(fingerprint)
        return True

    def commit(self, step):
        if self.pending:
            with self.path.open("a", encoding="utf-8") as stream:
                for row in self.pending:
                    stream.write(json.dumps(row | {"step": step}, ensure_ascii=False) + "\n")
            self.pending.clear()


def collect_candidates(model, tokenizer, pool, traces, args, device, bf16, phase):
    model.eval()
    candidates = []
    tried = kept = 0
    totals = Counter()
    adopted = Counter()
    while kept < args.groups_per_step and tried < args.max_attempts:
        count = min(args.groups_per_step - kept, args.max_attempts - tried)
        groups, checks = [], []
        for _ in range(count):
            problem = pool.sample(args.max_level)
            prefix, responses, texts = sample_group(model, tokenizer, problem, args, device, bf16)
            groups.append((problem, prefix, responses, texts))
            checks.extend((problem, text) for text in texts)
        verdicts = iter(verify_batch(checks, phase=phase, workers=args.workers))
        for problem, prefix, responses, texts in groups:
            tried += 1
            rewards = []
            for ids, text in zip(responses, texts, strict=True):
                verdict = next(verdicts)
                rewards.append(verdict.reward)
                totals.update(dict(samples=1, reward=verdict.reward, compiled=int(verdict.compiled),
                                   success=int(verdict.success), format=int(verdict.format_ok),
                                   tokens=len(ids)))
                thought = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
                if thought:
                    totals["think_tokens"] += len(tokenizer.encode(thought.group(1)))
                if verdict.success and traces.add(problem, text):
                    adopted[problem.template] += 1
            if max(rewards) == min(rewards):
                continue
            advantages = centered_rewards(rewards, args.advantage)
            candidates.extend(Candidate(prefix, ids, adv)
                              for ids, adv in zip(responses, advantages, strict=True))
            kept += 1
    n = totals["samples"]
    metrics = dict(sampled_groups=tried, retained_groups=kept, samples=n,
                   mean_reward=totals["reward"] / n, compile_rate=totals["compiled"] / n,
                   format_rate=totals["format"] / n, success_rate=totals["success"] / n,
                   avg_think_tokens=totals["think_tokens"] / n, avg_response_tokens=totals["tokens"] / n,
                   tier2_added=sum(adopted.values()), tier2_adoption_rate=sum(adopted.values()) / n,
                   tier2_by_template=dict(adopted))
    return candidates, metrics


def update_policy(model, tokenizer, optimizer, candidates, args, device, bf16):
    """Freeze behavior likelihoods for every token before the first optimizer step."""
    batches = [candidates[i:i+args.micro_batch] for i in range(0, len(candidates), args.micro_batch)]
    total_tokens = sum(len(item.response) for item in candidates)
    entropy_sum = 0.0
    with torch.no_grad():
        for batch in batches:
            chosen, entropy = token_scores(model, batch, tokenizer, device, bf16, args.temperature, True)
            entropy_sum += entropy
            for item, logp in zip(batch, chosen.cpu().split([len(c.response) for c in batch]), strict=True):
                item.old_logp = logp
    model.train()
    loss_total = 0.0
    for _ in range(args.policy_epochs):
        for batch in batches:
            current, _ = token_scores(model, batch, tokenizer, device, bf16, args.temperature)
            old = torch.cat([c.old_logp for c in batch]).to(device)
            adv = torch.cat([torch.full((len(c.response),), c.advantage) for c in batch]).to(device)
            loss = clipped_surrogate(current, old, adv, args.clip_low, args.clip_high) / total_tokens
            loss.backward()
            loss_total += loss.item()
        norm = optimizer_step(model, optimizer, args.grad_clip)
    return dict(loss=loss_total / args.policy_epochs, entropy=entropy_sum / total_tokens,
                grad_norm=norm, update_tokens=total_tokens)


def train(args):
    validate_common(args)
    if not args.sft or not args.gate:
        raise ValueError("provide --sft and --gate from a held-out evaluation")
    if args.group_size < 2 or min(args.groups_per_step, args.micro_batch, args.max_new_tokens, args.policy_epochs) < 1:
        raise ValueError("use at least two candidates per prompt and positive batch sizes")
    if (args.max_attempts < args.groups_per_step or args.temperature <= 0 or not 0 <= args.clip_low < 1
            or args.clip_high < 0 or not 0 <= args.phase_a_fraction <= 1 or not 1 <= args.max_level <= 4):
        raise ValueError("invalid dynamic sampling, temperature, clipping, difficulty, or phase configuration")
    device, bf16 = setup(args)
    tokenizer, tok_hash = load_tokenizer(args.tokenizer)
    args.sft_sha256 = check_gate(args.gate, args.sft, tok_hash)
    state = load_state(args.resume or args.sft)
    if state["tokenizer_sha256"] != tok_hash or state["stage"] != ("rlvr" if args.resume else "sft"):
        raise ValueError("checkpoint has a different training stage or tokenizer")
    if args.resume and state["args"].get("sft_sha256") not in (None, args.sft_sha256):
        raise ValueError("this RLVR run started from a different SFT checkpoint")
    model = make_model(state, device)
    optimizer = make_optimizer(model, args)
    start = restore(state, "rlvr", tok_hash, optimizer, device) if args.resume else 0
    del state
    if start >= args.steps:
        raise ValueError("checkpoint has already reached --steps")
    pool = ProblemPool(args.data, args.examples, args.seed)
    log = TrainingLog(args, start)
    traces = VerifiedTraces(log.directory / "tier2.jsonl")
    try:
        for step in range(start + 1, args.steps + 1):
            phase = args.phase
            if phase == "auto":
                phase = "A" if step - 1 < args.steps * args.phase_a_fraction else "B"
            candidates, sample_metrics = collect_candidates(model, tokenizer, pool, traces, args, device, bf16, phase)
            if not candidates:
                traces.commit(step)
                log.write(dict(step=step, phase=phase, updated=False, **sample_metrics))
                raise RuntimeError(f"No nonconstant reward group after {sample_metrics['sampled_groups']} prompts; "
                                   "see metrics.jsonl and re-evaluate the SFT policy or increase --max-attempts")
            if device.type == "cuda":
                torch.cuda.empty_cache()
            train_metrics = update_policy(model, tokenizer, optimizer, candidates, args, device, bf16)
            traces.commit(step)
            log.write(dict(step=step, phase=phase, updated=True, **sample_metrics, **train_metrics))
            if step % args.save_every == 0 or step == args.steps:
                save_state(log.directory, "rlvr", step, model, optimizer, tok_hash, args)
    finally:
        log.close()


def main(argv=None):
    parser = common_parser(__doc__)
    parser.add_argument("--sft", type=Path)
    parser.add_argument("--gate", type=Path)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--groups-per-step", type=int, default=4)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--max-attempts", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--max-level", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--advantage", choices=("dr-grpo", "grpo"), default="dr-grpo")
    parser.add_argument("--clip-low", type=float, default=0.2)
    parser.add_argument("--clip-high", type=float, default=0.28)
    parser.add_argument("--policy-epochs", type=int, default=2)
    parser.add_argument("--phase", choices=("auto", "A", "B"), default="auto")
    parser.add_argument("--phase-a-fraction", type=float, default=0.5)
    parser.add_argument("--compile-decode", action=BooleanOptionalAction, default=None,
                        help="Compile the cached decode step. Defaults to on for CUDA.")
    train(parse_config(parser, argv))


if __name__ == "__main__":
    main()
