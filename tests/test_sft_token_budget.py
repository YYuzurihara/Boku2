import json
import random
import re

import pytest
import torch

from boku2.data.generator import TrainingStream, name_bucket
from boku2.tokenizer.train_bpe import BokuTokenizer, format_completion, format_prompt
from boku2.train import sft
from boku2.train.training import load_state


def test_stream_uses_distinct_train_names_and_resumable_cursor():
    stream = TrainingStream(seed=1234)
    rows = [stream.sample(4) for _ in range(1000)]
    names = [re.search(r"pub fn (\w+)", row.prompt)[1] for row in rows]
    assert len(set(names)) == len(names)
    assert all(name_bucket(name) < 8 for name in names)
    resumed = TrainingStream(stream.seed, stream.next_index)
    rng = random.getstate()
    expected = [stream.sample(4) for _ in range(20)]
    random.setstate(rng)
    assert [resumed.sample(4) for _ in range(20)] == expected


def test_token_budget_and_interrupted_resume(tmp_path, monkeypatch):
    tokenizer = BokuTokenizer.train(["pub fn demo(x: i64) -> i64 { x }"], 320)
    tok_path = tmp_path / "tokens"
    tokenizer.save(tok_path)
    goal = 2400
    args = ["--tokenizer", str(tok_path), "--device", "cpu", "--preset", "tiny", "--seed", "42",
            "--batch-size", "2", "--grad-accum", "2", "--target-tokens", str(goal),
            "--steps", "1", "--save-every", "1"]
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    sft.main(args + ["--output", str(full)])
    expected = load_state(full / "last.pt")
    log = [json.loads(line) for line in (full / "metrics.jsonl").read_text().splitlines()]
    stream = TrainingStream(42)
    random.seed(42)
    examples = tokens = assistant = 0
    for item in log:
        while examples < item["examples_seen"]:
            example = stream.sample(item["max_level"])
            answer_len = len(tokenizer.encode(format_completion(example.reasoning, example.reference)))
            last_length = len(tokenizer.encode(format_prompt(example.prompt))) + answer_len
            tokens += last_length
            assistant += answer_len
            examples += 1
        assert item["data_tokens_seen"] == tokens
        assert item["assistant_tokens_seen"] == assistant
    assert tokens - last_length < goal <= tokens
    assert expected["sft_progress"]["next_index"] == stream.next_index
    assert len(log) > 1

    save = sft.save_state
    def interrupt_after_checkpoint(*args, **kwargs):
        save(*args, **kwargs)
        raise InterruptedError("simulated interruption")

    with monkeypatch.context() as patch:
        patch.setattr(sft, "save_state", interrupt_after_checkpoint)
        with pytest.raises(InterruptedError):
            sft.main(args + ["--output", str(resumed)])
    sft.main(["--resume", str(resumed / "last.pt")])
    actual = load_state(resumed / "last.pt")
    assert actual["step"] == expected["step"]
    assert actual["sft_progress"] == expected["sft_progress"]
    for key, weight in actual["model"].items():
        assert torch.equal(weight, expected["model"][key])
