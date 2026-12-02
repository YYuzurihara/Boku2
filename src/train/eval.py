"""Evaluate held-out programs and compare checkpoints on matched problems."""

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np


def pass_at_k(n, correct, k):
    """Probability that a size-k subset drawn without replacement has a success."""
    if not (0 <= correct <= n and 1 <= k <= n):
        raise ValueError("Require 0 <= correct <= n and 1 <= k <= n")
    return 1.0 - math.comb(n - correct, k) / math.comb(n, k)


def problem_metrics(row, ks):
    n = row["samples"]
    return {
        **{f"pass@{k}": pass_at_k(n, row["correct"], k) for k in ks},
        "format_rate": row["formatted"] / n,
        "compile_rate": row["compiled"] / n,
        "avg_think_tokens": row["think_tokens"] / n,
    }


def summarize(rows, seed, ks, baseline=None):
    """Pair at the problem level before resampling to retain within-prompt dependence."""
    matrix = [problem_metrics(row, ks) for row in rows]
    names = list(matrix[0])
    values = np.array([list(row.values()) for row in matrix])
    if baseline is not None:
        other = [problem_metrics(row, ks) for row in baseline]
        values -= np.array([list(row.values()) for row in other])
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(2000):
        indices = rng.integers(len(values), size=len(values))
        draws.append(values[indices].mean(axis=0))
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    return {
        "metrics": dict(zip(names, values.mean(axis=0).tolist())),
        "ci95": {name: [float(lo), float(hi)] for name, lo, hi in zip(names, low, high)},
    }


def compare(before, after):
    for key in ("split", "levels", "seed", "samples_per_problem", "temperature",
                "max_new_tokens", "ks", "tokenizer_sha256"):
        if before[key] != after[key]:
            raise ValueError(f"Evaluation settings differ: {key}")
    def key_for(row):
        return row["id"], row["prompt_sha256"]
    first = {key_for(row): row for row in before["problems"]}
    last = {key_for(row): row for row in after["problems"]}
    if first.keys() != last.keys() or not first or len(first) != len(before["problems"]) or len(last) != len(after["problems"]):
        raise ValueError("The reports must contain the same unique held-out problems")
    keys = sorted(first)
    return {
        "before": before["checkpoint_sha256"], "after": after["checkpoint_sha256"],
        "problem_count": len(keys), "direction": "after minus before",
        **summarize([last[k] for k in keys], before["seed"], before["ks"], [first[k] for k in keys]),
    }


def evaluate(args):
    import torch
    from boku2.data.generator import generate_problem
    from boku2.inference import file_sha256, load_policy, sample
    from boku2.verifier.rust_sandbox import verify_batch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_policy(args.checkpoint, args.tokenizer, device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    report_rows = []
    failures = {}
    status_counts = Counter()
    compile_error_codes = Counter()
    seen = set()
    for i in range(args.problems):
        # Walk every template in each level even when the two cycle lengths share factors.
        problem = generate_problem(i // len(args.levels), split=args.split, seed=args.seed,
                                   level=args.levels[i % len(args.levels)])
        prompt_hash = hashlib.sha256(problem.prompt.encode()).hexdigest()
        if prompt_hash in seen:
            raise ValueError(f"Duplicate held-out prompt: {problem.id}")
        seen.add(prompt_hash)
        row = dict(id=problem.id, prompt_sha256=prompt_hash, template=problem.template, level=problem.level,
                   samples=args.samples, compiled=0, formatted=0, correct=0, think_tokens=0)
        for start in range(0, args.samples, args.batch_size):
            n = min(args.batch_size, args.samples - start)
            outputs = sample(model, tokenizer, problem.prompt, n, args.max_new_tokens,
                             args.temperature, generator)
            verdicts = verify_batch([(problem, output) for output in outputs], phase="B", workers=args.workers)
            for output, verdict in zip(outputs, verdicts, strict=True):
                status_counts[verdict.status] += 1
                if verdict.status == "compile_error":
                    # Count affected candidates once per rustc error code.
                    codes = set(re.findall(r"(?m)^error\[(E\d{4})\]", verdict.diagnostic))
                    compile_error_codes.update(codes or {"uncoded"})
                row["correct"] += int(verdict.success)
                row["compiled"] += int(verdict.compiled)
                row["formatted"] += int(verdict.format_ok)
                thinking = re.match(r"\s*<think>(.*?)</think>", output, re.DOTALL)
                if thinking:
                    row["think_tokens"] += len(tokenizer.encode(thinking.group(1)))
                if not verdict.success and verdict.status not in failures:
                    failure = dict(id=problem.id, prompt=problem.prompt, output=output,
                                   diagnostic=verdict.diagnostic[:2000])
                    if verdict.failed_cases:
                        index = verdict.failed_cases[0]
                        failure["first_unpassed_case"] = dict(index=index, rust_call=problem.tests[index])
                    failures[verdict.status] = failure
        report_rows.append(row)
        print(f"[{i+1}/{args.problems}] {problem.id}: {row['correct']}/{args.samples}", flush=True)
    token_path = Path(args.tokenizer)
    return {
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "tokenizer_sha256": file_sha256(token_path / "tokenizer.json" if token_path.is_dir() else token_path),
        "split": args.split, "seed": args.seed, "levels": args.levels,
        "samples_per_problem": args.samples, "problem_count": len(report_rows), "ks": args.ks,
        "temperature": args.temperature, "max_new_tokens": args.max_new_tokens,
        "status_counts": dict(status_counts), "compile_errors_by_code": dict(compile_error_codes),
        "failure_examples": failures, "problems": report_rows,
        **summarize(report_rows, args.seed, args.ks),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run")
    run.add_argument("--checkpoint", required=True)
    run.add_argument("--tokenizer", required=True)
    run.add_argument("--problems", type=int, default=100)
    run.add_argument("--split", choices=("val", "test"), default="test")
    run.add_argument("--levels", nargs="+", type=int, choices=range(1, 5), default=[1, 2])
    run.add_argument("--samples", type=int, default=8)
    run.add_argument("--ks", type=int, nargs="+", default=[1, 8])
    run.add_argument("--batch-size", type=int, default=8)
    run.add_argument("--max-new-tokens", type=int, default=384)
    run.add_argument("--temperature", type=float, default=0.8)
    run.add_argument("--workers", type=int)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--device")
    diff = sub.add_parser("compare")
    diff.add_argument("before", type=Path)
    diff.add_argument("after", type=Path)
    for command in (run, diff):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "run":
        if min(args.problems, args.samples, args.batch_size, args.max_new_tokens, min(args.ks)) < 1 or max(args.ks) > args.samples:
            parser.error("Counts must be positive; each k must be at most --samples")
        if args.temperature <= 0:
            parser.error("Use a positive sampling temperature for pass@k")
        result = evaluate(args)
    else:
        result = compare(*(json.loads(path.read_text(encoding="utf-8")) for path in (args.before, args.after)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
