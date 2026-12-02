"""Collect verifier-approved model completions for Tier 2 rejection-sampling SFT."""

import argparse
from collections import Counter
import json
from pathlib import Path

from boku2.inference import file_sha256, load_policy
from .rlvr import VerifiedTraces, sample_group
from boku2.data.dataset import ProblemPool
from .training import setup
from boku2.verifier.rust_sandbox import verify_batch


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft", "--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--examples", type=int, default=50_000)
    parser.add_argument("--problems", type=int, default=100)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-level", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--compile-decode", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--seed", type=int, default=3123)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp32"), default="auto")
    args = parser.parse_args(argv)
    if min(args.examples, args.problems, args.group_size, args.max_new_tokens) < 1 or args.temperature <= 0:
        parser.error("counts and sampling temperature must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / "tier2.jsonl"
    summary = args.output / "rft-summary.json"
    if destination.exists() or summary.exists():
        parser.error("choose a new output directory for this collection")
    device, bf16 = setup(args)
    model, tokenizer = load_policy(args.sft, args.tokenizer, device)
    pool = ProblemPool(args.data, args.examples, args.seed)
    traces = VerifiedTraces(destination)
    # An empty trace file and summary distinguish a measured zero yield from a missing run.
    destination.touch(exist_ok=False)
    tried, passed, accepted = Counter(), Counter(), Counter()
    for i in range(1, args.problems + 1):
        problem = pool.sample(args.max_level)
        _, _, outputs = sample_group(model, tokenizer, problem, args, device, bf16)
        results = verify_batch([(problem, text) for text in outputs], phase="B", workers=args.workers)
        for text, verdict in zip(outputs, results, strict=True):
            tried[problem.template] += 1
            if verdict.success:
                passed[problem.template] += 1
                if traces.add(problem, text):
                    accepted[problem.template] += 1
        traces.commit(i)
    n = sum(tried.values())
    report = dict(checkpoint_sha256=file_sha256(args.sft), seed=args.seed, samples=n,
                  passed=sum(passed.values()), unique_traces=sum(accepted.values()),
                  adoption_rate=sum(accepted.values()) / n, sampled_by_template=tried,
                  passed_by_template=passed, accepted_by_template=accepted)
    summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
