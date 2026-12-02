from argparse import Namespace
import json

import pytest
import torch

from boku2.inference import file_sha256
from boku2.model.config import ModelConfig
from boku2.model.qwen3 import Boku2
from boku2.data.dataset import packed_batch, shifted_batch
from boku2.train.training import TrainingLog, check_gate, load_state, make_optimizer, restore, save_state


def test_assistant_loss_mask_and_isolated_packing():
    device = torch.device("cpu")
    rows = [([1, 2, 3], [4, 5, 6]), ([7, 8], [9, 6])]
    x, y = shifted_batch(rows, 0, device)
    assert y.tolist() == [[-100, -100, 4, 5, 6], [-100, 9, 6, -100, -100]]
    packed, targets, mask = packed_batch(rows, 0, device, 10)
    assert packed.tolist() == [[1, 2, 3, 4, 5, 7, 8, 9]]
    assert targets.tolist() == [[-100, -100, 4, 5, 6, -100, 9, 6]]
    assert not mask[0, 0, 5:, :5].any()
    model = Boku2(ModelConfig.preset("tiny", vocab_size=16)).eval()
    with torch.no_grad():
        reference = model(x)
        logits = model(packed, attention_mask=mask)
    torch.testing.assert_close(logits[0, 5:], reference[1, :3], atol=1e-5, rtol=1e-4)


def test_checkpoint_preserves_sampling_and_optimizer(tmp_path):
    torch.manual_seed(123)
    device = torch.device("cpu")
    model = Boku2(ModelConfig.preset("tiny", vocab_size=16))
    options = Namespace(lr=1e-3, weight_decay=0.1)
    optimizer = make_optimizer(model, options)
    model(torch.ones((2, 3), dtype=torch.long)).sum().backward()
    optimizer.step()
    save_state(tmp_path, "sft", 5, model, optimizer, "tok", options)
    expected_next = torch.rand(3)
    state = load_state(tmp_path / "last.pt")
    fresh = make_optimizer(model, options)
    assert restore(state, "sft", "tok", fresh, device) == 5
    torch.testing.assert_close(torch.rand(3), expected_next)
    assert fresh.state_dict()["state"].keys() == optimizer.state_dict()["state"].keys()
    with pytest.raises(ValueError, match="tokenizer"):
        restore(state, "sft", "wrong", fresh, device)


def test_gate_uses_checkpoint_identity_and_strict_thresholds(tmp_path):
    ckpt, gate = tmp_path / "sft.pt", tmp_path / "gate.json"
    ckpt.write_bytes(b"weights")
    report = dict(checkpoint_sha256=file_sha256(ckpt), tokenizer_sha256="tok", split="val",
                  levels=[1, 2], samples_per_problem=8, problem_count=4,
                  metrics={"pass@8": 0.16, "format_rate": 0.96})
    gate.write_text(json.dumps(report))
    check_gate(gate, ckpt, "tok")
    for key, threshold in (("pass@8", 0.15), ("format_rate", 0.95)):
        gate.write_text(json.dumps(report | {"metrics": report["metrics"] | {key: threshold}}))
        with pytest.raises(ValueError, match="requires validation"):
            check_gate(gate, ckpt, "tok")
    gate.write_text(json.dumps(report | {"split": "train"}))
    with pytest.raises(ValueError):
        check_gate(gate, ckpt, "tok")


def test_resume_removes_uncommitted_traces_and_partial_metrics(tmp_path):
    saved = tmp_path / "last.pt"
    saved.touch()
    log_path = tmp_path / "metrics.jsonl"
    log_path.write_text('{"step": 1}\n{"step": 2}\n{"step":')
    traces = tmp_path / "tier2.jsonl"
    traces.write_text('{"step": 1}\n{"step": 2}\n')
    log = TrainingLog(Namespace(output=tmp_path, resume=saved, tensorboard=False), 1)
    assert log_path.read_text() == '{"step": 1}\n'
    assert traces.read_text() == '{"step": 1}\n'
    log.close()
