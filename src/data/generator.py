"""Seeded Rust task generation. Only the verifier sees the hidden Rust oracle."""

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
from string import Template as Rust

from .templates.patterns import PATTERNS
from .test_builder import argument_values, build_test_harness


NAME_PREFIXES = ("compute", "find", "derive", "resolve", "select")
NAME_SPACE = len(NAME_PREFIXES) * 26**6
SPLIT_BUCKETS = {"train": range(8), "val": range(8, 9), "test": range(9, 10)}


def name_bucket(name):
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "big") % 10


@dataclass(frozen=True)
class TrainingExample:
    prompt: str
    reasoning: str
    reference: str


@dataclass(frozen=True)
class Problem:
    id: str
    split: str
    level: int
    template: str
    prompt: str
    reasoning: str
    reference: str
    tests: list[str]  # Calls on edge and random inputs, without a module prefix.

    @property
    def completion(self):
        return f"<think>\n{self.reasoning}\n</think>\n\n<code>\n{self.reference}\n</code>"

    @property
    def test_harness(self):
        return self.build_test_harness()

    def build_test_harness(self, marker=None):
        return build_test_harness(self, marker)

    def to_dict(self):
        return dict(id=self.id, split=self.split, difficulty=self.level, template=self.template,
                    prompt=self.prompt, reasoning=self.reasoning, reference_solution=self.reference,
                    tests=self.tests, test_harness=self.test_harness)

    @classmethod
    def from_dict(cls, row):
        return cls(row["id"], row["split"], row["difficulty"], row["template"], row["prompt"],
                   row["reasoning"], row["reference_solution"], row["tests"])


def generate_problem(index: int, split="train", seed=0, level=None) -> Problem:
    """A given (seed, split, index, level) identifies a reproducible task."""
    split = "test" if split == "eval" else split
    if split not in ("train", "val", "test") or index < 0 or level not in (None, 1, 2, 3, 4):
        raise ValueError("invalid split, negative index, or level outside 1..4")
    return _render_problem(index, split, seed, level)


def _render_problem(index, split, seed, level, stream_name=None):
    rng = random.Random(f"boku2-v1/{seed}/{split}/{index}/{level}")
    available = [p for p in PATTERNS if level is None or p.level == level]
    pattern = available[index % len(available)]
    ty = rng.choice(("i32", "i64"))
    variables = {"ty": ty, "k": rng.randint(2, 9),
                 "a": rng.choice(("input", "values", "items", "source", "data")),
                 "b": rng.choice(("target", "key", "bound", "other", "next_value"))}
    substitute = lambda text: Rust(text).substitute(variables)
    # Deterministic name partition precludes exact prompt overlap even across different seeds.
    name = stream_name
    if name is None:
        while True:
            name = rng.choice(NAME_PREFIXES)
            name += "_" + "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=6))
            if name_bucket(name) in SPLIT_BUCKETS[split]:
                break
    args = list(pattern.args)
    rng.shuffle(args)
    declarations = ", ".join(f"{variables[key]}: {substitute(type_)}" for key, type_, _ in args)
    signature = f"pub fn {name}{pattern.generics}({declarations}) -> {substitute(pattern.result)}"
    comment = rng.choice(("Return ", "Compute ", "Find ")) + substitute(pattern.spec) + "."
    body = "\n".join("    " + line for line in substitute(pattern.body).splitlines())
    prompt = "/// " + comment + "\n" + signature
    reference = signature + " {\n" + body + "\n}"
    if stream_name is not None:
        return TrainingExample(prompt, pattern.plan, reference)
    values = [argument_values(kind, ty, rng) for _, _, kind in args]
    # Cycle shorter edge-case sets so longer random/Unicode sets are fully exercised.
    calls = [name + "(" + ", ".join(v[i % len(v)] for v in values) + ")"
             for i in range(max(map(len, values)))]
    return Problem(f"{split}-{seed}-L{level or 'all'}-{index}", split, pattern.level, pattern.name,
                   prompt, pattern.plan, reference,
                   list(dict.fromkeys(calls)))


class TrainingStream:
    """Walk distinct train-split names without storing a corpus or a deduplication set."""

    def __init__(self, seed, next_index=0):
        self.seed = seed
        self.next_index = next_index
        self.offset = random.Random(seed).getrandbits(32)

    def name_at(self, index):
        # Cycle-walk a seeded permutation over 32-bit integers into the name space.
        # Xor-shifts and multiplication by odd numbers are invertible. The mixing
        # keeps nearby template indices from sharing easily predictable letters.
        number = index
        while True:
            number = (number + self.offset) & 0xffffffff
            number = ((number ^ (number >> 16)) * 0x85ebca6b) & 0xffffffff
            number = ((number ^ (number >> 13)) * 0xc2b2ae35) & 0xffffffff
            number ^= number >> 16
            if number < NAME_SPACE:
                break
        prefix, suffix = divmod(number, 26**6)
        letters = []
        for _ in range(6):
            suffix, letter = divmod(suffix, 26)
            letters.append(chr(ord("a") + letter))
        return NAME_PREFIXES[prefix] + "_" + "".join(letters)

    def sample(self, max_level):
        level = random.randint(1, max_level)
        while self.next_index < NAME_SPACE:
            index = self.next_index
            self.next_index += 1
            name = self.name_at(index)
            if name_bucket(name) in SPLIT_BUCKETS["train"]:
                return _render_problem(index, "train", self.seed, level, stream_name=name)
        raise RuntimeError("all distinct training names have been consumed")


def load_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for row in stream:
            if row.strip():
                yield Problem.from_dict(json.loads(row))


def write_jsonl(path, count, split="train", seed=0, level=None):
    if count <= 0:
        raise ValueError("count must be positive")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    templates, levels, seen = Counter(), Counter(), set()
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for i in range(count):
            problem = generate_problem(i, split, seed, level)
            templates[problem.template] += 1
            levels[problem.level] += 1
            seen.add(hashlib.sha256(problem.prompt.encode()).digest())
            stream.write(json.dumps(problem.to_dict(), ensure_ascii=False) + "\n")
    return {"count": count, "split": split, "seed": seed, "templates": dict(templates),
            "levels": dict(levels), "duplicate_fraction": 1 - len(seen) / count}


def main():
    parser = argparse.ArgumentParser(description="Generate a reproducible Tier 1 Rust dataset.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", required=True, type=int)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--split", default="train", choices=("train", "val", "test"))
    parser.add_argument("--level", type=int, choices=range(1, 5))
    args = parser.parse_args()
    print(json.dumps(write_jsonl(args.output, args.count, args.split, args.seed, args.level), indent=2))


if __name__ == "__main__":
    main()
