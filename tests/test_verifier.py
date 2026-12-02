import shutil
import sys

import pytest

from boku2.data.generator import generate_problem
from boku2.verifier.rust_sandbox import verify, verify_batch


def completion(code):
    return "<think>Implement the operation.</think>\n<code>" + code + "</code>"


def test_rejects_invalid_format_and_prohibited_apis_before_compilation():
    p = generate_problem(3)
    for text in ("", p.reference, p.completion * 2, p.completion + "extra"):
        result = verify(p, text)
        assert (result.status, result.reward) == ("format_error", -0.5)
    for code in ("unsafe {}", "std::fs", "std :: process", "std::{net}", 'include_bytes!("a")'):
        result = verify(p, completion(code))
        assert (result.status, result.reward) == ("blocked", -1.0)


@pytest.mark.skipif(sys.platform != "linux" or not all(map(shutil.which, ("rustc", "bwrap", "prlimit"))),
                    reason="requires Linux with rustc, bubblewrap and prlimit")
def test_compile_borrow_partial_full_and_execution_limits():
    p = generate_problem(3)
    signature = p.prompt.splitlines()[-1]
    code = [
        p.reference,
        signature + " { % }",
        signature + " { let v = vec![1]; let w = v; v.len() as i8 }",
        signature + " { -1 }",
        signature + " { loop {} }",
        signature + ' { loop { println!("{}", "a".repeat(4096)); } }',
    ]
    full, syntax, borrow, partial, timeout, output = verify_batch([(p, completion(c)) for c in code])
    assert full.success and full.reward == 1.3
    assert syntax.status == borrow.status == "compile_error"
    assert syntax.reward == borrow.reward == 0.1
    assert "E0382" in borrow.diagnostic
    assert partial.status == "test_failure" and 0 < partial.passed < partial.total
    assert partial.reward == pytest.approx(0.3 + 0.5 * partial.passed / partial.total)
    assert verify(p, completion(code[3]), phase="B").reward == 0.3
    assert timeout.status == "timeout" and timeout.reward == 0.3
    assert output.status == "output_limit" and len(output.diagnostic) <= 4096
