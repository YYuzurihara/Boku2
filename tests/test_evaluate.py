from types import SimpleNamespace

import pytest

from boku2.train.eval import compare, evaluate, pass_at_k


def test_pass_estimator():
    assert pass_at_k(8, 1, 1) == 1 / 8
    assert pass_at_k(16, 2, 8) == pytest.approx(1 - 8 * 7 / (16 * 15))
    assert pass_at_k(8, 0, 8) == 0
    with pytest.raises(ValueError):
        pass_at_k(2, 1, 8)


def test_paired_bootstrap_keeps_alignment():
    config = dict(split="test", levels=[1], seed=1, samples_per_problem=8, temperature=0.8,
                  max_new_tokens=100, ks=[1, 8], tokenizer_sha256="t", checkpoint_sha256="m")
    def row(id_, correct):
        return dict(id=id_, prompt_sha256=id_, samples=8, correct=correct, formatted=8,
                    compiled=correct, think_tokens=128)
    first = dict(config, problems=[row("a", 0), row("b", 2)])
    second = dict(config, problems=[row("b", 3), row("a", 1)])
    report = compare(first, second)
    assert report["metrics"]["pass@1"] == 0.125
    assert report["ci95"]["compile_rate"] == [0.125, 0.125]
    with pytest.raises(ValueError):
        compare(first, dict(second, temperature=1.0))
    with pytest.raises(ValueError):
        compare(first, dict(second, problems=[row("a", 0)]))


def test_failure_details_stay_out_of_the_prompt(tmp_path, monkeypatch):
    from boku2 import inference
    from boku2.data.generator import generate_problem
    from boku2.verifier import rust_sandbox
    from boku2.verifier.reward import Verdict

    problem = generate_problem(0, split="test", seed=7, level=1)
    checkpoint, tokenizer = tmp_path / "sft.pt", tmp_path / "tok.json"
    checkpoint.write_bytes(b"model")
    tokenizer.write_bytes(b"vocab")
    monkeypatch.setattr(inference, "load_policy", lambda *_: (None, None))
    def sample(_model, _tokenizer, prompt, *_):
        assert prompt == problem.prompt and problem.tests[0] not in prompt
        return ["candidate1", "candidate2"]
    monkeypatch.setattr(inference, "sample", sample)
    monkeypatch.setattr(rust_sandbox, "verify_batch", lambda *_args, **_kwargs: [
        Verdict("compile_error", 0.1, True, False, 0, 2, "error[E0425]: name\nerror[E0425]: name2"),
        Verdict("test_failure", 0.3, True, True, 1, 2, "assertion failed", (1,)),
    ])
    args = SimpleNamespace(device="cpu", checkpoint=checkpoint, tokenizer=tokenizer, seed=7,
                           problems=1, levels=[1], split="test", samples=2, batch_size=2,
                           max_new_tokens=32, temperature=1, workers=1, ks=[1, 2])
    report = evaluate(args)
    assert report["compile_errors_by_code"] == {"E0425": 1}
    assert report["failure_examples"]["test_failure"]["first_unpassed_case"] == {
        "index": 1, "rust_call": problem.tests[1],
    }
