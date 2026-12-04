"""Build hidden Rust oracle assertions from concrete edge cases and random inputs."""

import json
import re


def build_test_harness(problem, marker=None, *, candidate_name=None):
    # The oracle lives in a private sibling module, outside the candidate's scope.
    # Calling the actual reference avoids duplicating Rust's numeric/string semantics.
    signature = problem.prompt.splitlines()[-1]
    name = problem.tests[0].split("(", 1)[0]
    args = ", ".join(re.findall(r"(?:\(|, )([a-z_]\w*): ", signature))
    # Type-check candidate calls against the actual contract before comparing
    # them. A candidate-defined type cannot substitute its own equality rules.
    adapter = f"{signature} {{ super::super::candidate::{candidate_name or name}({args}) }}"
    cases = []
    for i, call in enumerate(problem.tests):
        receipt = f' println!("|{marker}:{i}|");' if marker is not None else ""
        cases.append(f"#[test] fn case_{i:03}() {{ assert_eq!(contract::{call}, oracle::{call});{receipt} }}")
    return "\n".join(("#[cfg(test)] mod checks {", "mod contract {", adapter, "}",
                      "mod oracle {", problem.reference, "}", *cases, "}"))

def _rust_string(value):
    return json.dumps(value, ensure_ascii=False)


def argument_values(kind, ty, rng):
    bits = int(ty[1:])
    lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    ints = [0, 1, -1, lo, hi, 3, -3, 2] + [rng.randint(-12, 12) for _ in range(5)]
    indices = [0, 0, 1, 2, 1, 3, 99, 4] + [rng.randrange(7) for _ in range(5)]
    if kind == "index":
        return [str(v) for v in indices]
    if kind == "int":
        return [str(v) for v in ints]
    if kind == "option":
        return ["None"] + [f"Some({v})" for v in ints]
    if kind == "pair":
        return [f"({v}, {w})" for v, w in zip(ints, reversed(ints))]
    if kind == "text":
        texts = ["", "λ", "a　猫🐈", " )(", "(()a)", "4294967296", "4294967295", "0003",
                 "0", "١", "()", ")("]
        alphabet = "a猫 β\t()09🐈"
        return [_rust_string(t) for t in texts + [
            "".join(rng.choices(alphabet, k=rng.randrange(12))) for _ in range(5)]]
    if kind == "graph":
        graphs = [[], [[]], [[1], []], [[1], [2], [0]], [[2, 99], [], [1]], [[0], []]]
        for _ in range(7):
            size = rng.randrange(2, 8)
            graphs.append([rng.choices(range(size + 1), k=rng.randrange(4)) for _ in range(size)])
        return ["&[" + ", ".join("vec!" + str(row) for row in graph) + "]" for graph in graphs]
    # Some generic cases deliberately change the instantiated type.
    if kind == "generic_slice":
        return ['&[] as &[String]', '&["猫".to_owned(), "a".to_owned()]', '&[true, false]'] + [
            "&" + str(rng.choices(range(-8, 9), k=rng.randrange(1, 10))) + " as &[i32]" for _ in range(8)]
    if kind == "iterator":
        return ['std::iter::empty::<String>()', '["a", "猫"].into_iter()', '[true].into_iter()'] + [
            f"({x}i32..{y}i32)" for x, y in zip(ints[5:], reversed(ints[5:]))]
    arrays = [[], [0], [-1, -3, 1], [lo, -7, hi], [hi, hi], [2, -1, 2], [0, 0, 0], [-2, 9, -3]]
    arrays.extend(rng.choices(range(-12, 13), k=rng.randrange(1, 13)) for _ in range(5))
    if kind == "small_slice":
        arrays[3:5] = [[-(2**31), 1, 2**31 - 1], [2**31 - 1] * 3]
    if kind == "sorted":
        arrays = [sorted(a) for a in arrays]
    return ["&" + str(a) for a in arrays]
