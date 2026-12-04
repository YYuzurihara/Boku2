"""Regrade an archive of greedy completions against its original Rust problems."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, fields
from hashlib import sha256
import json
from pathlib import Path

from boku2.data.generator import Problem
from boku2.verifier.reward import Verdict
from boku2.verifier.rust_sandbox import verify_batch


def load_pairs(data, outputs):
    problems = {}
    prompts = set()
    with data.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            problem = Problem.from_dict(record)
            if problem.id in problems or problem.prompt in prompts:
                raise ValueError(f"Duplicate problem ID or prompt in {data}: {problem.id}")
            if record["test_harness"] != problem.test_harness:
                raise ValueError(f"Hidden tests differ for {problem.id}; use the dataset's generator version")
            problems[problem.id] = (problem, record.get("evaluation_category") or "base")
            prompts.add(problem.prompt)

    pairs = []
    with outputs.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            matched = problems.pop(row["id"], None)
            if matched is None:
                raise ValueError(f"Unknown or duplicate output ID: {row['id']}")
            problem, category = matched
            if (row["prompt"], row["category"], row["level"], row["template"]) != (
                problem.prompt, category, problem.level, problem.template
            ):
                raise ValueError(f"Prompt or problem metadata mismatch: {problem.id}")
            if row["total"] != len(problem.tests) or not isinstance(row["output"], str):
                raise ValueError(f"Hidden case count or completion mismatch: {problem.id}")
            pairs.append((problem, row))
    if problems or not pairs:
        raise ValueError(f"Expected one output per problem; {len(problems)} missing, {len(pairs)} matched")
    return pairs


def summarize(rows):
    transitions = defaultdict(Counter)
    improved = regressed = 0
    for row in rows:
        old = row["previous_verdict"]["status"]
        new = row["status"]
        transitions[old][new] += 1
        improved += old != "passed" and new == "passed"
        regressed += old == "passed" and new != "passed"
    return {
        "problems": len(rows),
        "passed_before": sum(row["previous_verdict"]["status"] == "passed" for row in rows),
        "passed_after": sum(row["status"] == "passed" for row in rows),
        "improved": improved,
        "regressed": regressed,
        "compiled_before": sum(row["previous_verdict"]["compiled"] for row in rows),
        "compiled": sum(row["compiled"] for row in rows),
        "formatted": sum(row["format_ok"] for row in rows),
        "statuses": Counter(row["status"] for row in rows),
        "status_transitions": transitions,
    }


def rescore(data, outputs, result, summary, workers):
    if len({p.resolve() for p in (data, outputs, result, summary)}) != 4:
        raise ValueError("Input and output paths must be distinct")
    pairs = load_pairs(data, outputs)
    verdicts = verify_batch([(p, row["output"]) for p, row in pairs], phase="B", workers=workers)
    rows = []
    categories = defaultdict(list)
    for (problem, original), verdict in zip(pairs, verdicts, strict=True):
        previous = {field.name: original[field.name] for field in fields(Verdict)}
        row = {**original, **asdict(verdict), "previous_verdict": previous}
        rows.append(row)
        categories[row["category"]].append(row)
    report = {
        "grading": "all_hidden_tests_with_unambiguous_public_function_binding",
        "data_sha256": sha256(data.read_bytes()).hexdigest(),
        "outputs_sha256": sha256(outputs.read_bytes()).hexdigest(),
        "overall": summarize(rows),
        "by_category": {key: summarize(group) for key, group in sorted(categories.items())},
    }
    result.parent.mkdir(parents=True, exist_ok=True)
    summary.parent.mkdir(parents=True, exist_ok=True)
    with result.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "outputs", "result", "summary"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    rescore(args.data, args.outputs, args.result, args.summary, args.workers)


if __name__ == "__main__":
    main()
