import pytest

from boku2.train.quant_eval import paired_summary


def test_quantization_delta_requires_identical_tokenized_inputs_and_seeds():
    def row(i, correct):
        return dict(id=str(i), prompt_token_sha256=f"p{i}", generation_seed=i, samples=1,
                    correct=correct, formatted=1, compiled=1, think_tokens=10)
    before = [row(0, 1), row(1, 1), row(2, 0), row(3, 0)]
    after = [*before[:2], row(2, 1), before[3]]
    delta = paired_summary(after, before, 42)
    assert delta["metrics"]["pass@1"] == 0.25
    assert delta["ci95"]["compile_rate"] == [0.0, 0.0]
    with pytest.raises(ValueError, match="tokenized"):
        paired_summary([dict(after[0], prompt_token_sha256="changed"), *after[1:]], before, 42)
    with pytest.raises(ValueError, match="seeds"):
        paired_summary([dict(after[0], generation_seed=8), *after[1:]], before, 42)
