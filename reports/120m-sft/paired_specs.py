"""Probe six semantic edits to familiar synthetic Rust problems using natural greedy generation."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

from boku2.data.generator import generate_problem
from boku2.data.templates.patterns import PATTERNS


EDITS = {
    "bit_rotate": ("rotated left", "rotated right", ".rotate_left(", ".rotate_right("),
    "count_below": ("strictly below", "strictly above", "v < ", "v > "),
    "largest_multiple": ("largest multiple", "smallest multiple", ".max()", ".min()"),
    "checked_option": (" plus ", " minus ", ".checked_add(", ".checked_sub("),
    "lower_bound": ("is at least", "is strictly greater than", "[mid] < ", "[mid] <= "),
    "generic_min": ("minimum element", "maximum element", ".min()", ".max()"),
}


def pairs():
    for name, (doc_before, doc_after, code_before, code_after) in EDITS.items():
        index = next(i for i, p in enumerate(PATTERNS) if p.name == name)
        for seed in (611, 612, 613, 614):
            p = generate_problem(index, "test", seed)
            fn = p.tests[0].split("(", 1)[0]
            if name in ("count_below", "lower_bound"):
                first_param = p.prompt.rsplit("\n", 1)[1].split("(", 1)[1].split(",", 1)[0]
                inputs = "&[2, 2, 3], 2" if "&[" in first_param else "2, &[2, 2, 3]"
            else:
                inputs = {"bit_rotate": "1", "largest_multiple": "&[0, 2520]",
                          "checked_option": "Some(0)", "generic_min": "&[1i32, 3i32]"}[name]
            p = replace(p, tests=list(dict.fromkeys([*p.tests, f"{fn}({inputs})"])))
            assert p.prompt.count(doc_before) == p.reference.count(code_before) == 1
            q = replace(p, prompt=p.prompt.replace(doc_before, doc_after),
                        reference=p.reference.replace(code_before, code_after))
            yield p, q


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["generate", "grade"])
    parser.add_argument("outputs", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    tasks = list(pairs())
    if args.operation == "generate":
        import torch
        from boku2.inference import load_policy, sample
        model, tok = load_policy(args.checkpoint, args.tokenizer, "cpu")
        with args.outputs.open("w", encoding="utf-8") as f:
            for p, q in tasks:
                for condition, task in [("original", p), ("edited", q)]:
                    out = sample(model, tok, task.prompt, 1, 384, 0.0, None)[0]
                    row = dict(condition=condition, id=task.id, template=p.template,
                               prompt=task.prompt, completion=out)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
        return
    from boku2.verifier.rust_sandbox import verify_batch
    rows = [json.loads(line) for line in args.outputs.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2 * len(tasks)
    checks = []
    for p, q in tasks:
        checks.extend([(p, p.completion), (q, q.completion), (q, p.completion)])
    for index, result in enumerate(verify_batch(checks, phase="B", workers=3)):
        if index % 3 != 2:
            assert result.success, result.diagnostic
        else:
            assert result.compiled and not result.success, "test suite must distinguish the edit"
    candidates = []
    for row, task in zip(rows, (t for pair in tasks for t in pair), strict=True):
        assert row["prompt"] == task.prompt and row["id"] == task.id
        candidates.append((task, row["completion"]))
    counts = {key: Counter() for key in ("original", "edited")}
    for row, verdict in zip(rows, verify_batch(candidates, phase="B", workers=3), strict=True):
        row.update(status=verdict.status, success=verdict.success, compiled=verdict.compiled,
                   passed=verdict.passed, total=verdict.total)
        counts[row["condition"]][verdict.status] += 1
    report = dict(pairs=len(tasks), temperatures=[0], samples_per_prompt=1, max_new_tokens=384,
                  status_counts=counts, rows=rows)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
