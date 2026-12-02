import shutil
import sys

import pytest

from boku2.data.generator import PATTERNS, generate_problem, load_jsonl, write_jsonl
from boku2.verifier.rust_sandbox import verify_batch


def test_reproducible_disjoint_splits_and_template_coverage(tmp_path):
    prompts = []
    for split in ("train", "val", "test"):
        file = tmp_path / f"{split}.jsonl"
        counts = write_jsonl(file, 60, split=split, seed=17)
        rows = list(load_jsonl(file))
        assert rows == [generate_problem(i, split, 17) for i in range(60)]
        assert counts["duplicate_fraction"] == 0
        assert counts["levels"].keys() == {1, 2, 3, 4}
        assert all("assert_eq!" not in row.prompt and "#[test]" not in row.prompt for row in rows)
        prompts.append({r.prompt for r in rows})
    assert all(a.isdisjoint(b) for i, a in enumerate(prompts) for b in prompts[i + 1:])
    assert len({p.name for p in PATTERNS if p.level <= 3}) >= 15


@pytest.mark.skipif(sys.platform != "linux" or not all(map(shutil.which, ("rustc", "bwrap", "prlimit"))),
                    reason="requires Linux with rustc, bubblewrap and prlimit")
def test_100_generated_references_pass_hidden_rust_tests():
    problems = [generate_problem(i, "test", seed=83) for i in range(100)]
    verdicts = verify_batch([(p, p.completion) for p in problems])
    assert [(p.id, v.status, v.diagnostic) for p, v in zip(problems, verdicts)
            if not v.success or v.reward != 1.3] == []
