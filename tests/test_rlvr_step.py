"""Exercise policy updates with a controlled rollout and a deterministic test oracle."""

from types import SimpleNamespace

import pytest
import torch

from boku2.train import rlvr
from boku2.model.config import ModelConfig
from boku2.model.qwen3 import Boku2
from boku2.train.training import make_optimizer


def test_centered_rewards_and_asymmetric_negative_advantage():
    assert rlvr.centered_rewards([1.3, 0.1, 0.1, -0.5]) == pytest.approx([1.05, -0.15, -0.15, -0.75])
    ratios = torch.tensor([2.0, 0.5, 2.0, 0.5])
    adv = torch.tensor([1., 1., -1., -1.])
    loss = rlvr.clipped_surrogate(ratios.log(), torch.zeros(4), adv, 0.2, 0.28)
    assert loss.item() == pytest.approx(-(1.28 + 0.5 - 2.0 - 0.8))


def test_dynamic_sampling_and_multiple_updates(monkeypatch, tmp_path):
    torch.manual_seed(42)
    model = Boku2(ModelConfig.preset("tiny", vocab_size=32))
    args = SimpleNamespace(groups_per_step=1, group_size=2, max_attempts=2, max_level=2,
                           advantage="dr-grpo", workers=1, temperature=0.9, micro_batch=1,
                           policy_epochs=2, clip_low=0.2, clip_high=0.28, grad_clip=1.0,
                           lr=0.001, weight_decay=0.0)
    problem = SimpleNamespace(id="train_0", split="train", level=1, template="sum", prompt="fixture")
    pool = SimpleNamespace(sample=lambda _: problem)
    tokenizer = SimpleNamespace(eos_id=2, pad_id=0, encode=lambda s: list(s.encode()))
    traces = rlvr.VerifiedTraces(tmp_path / "tier2.jsonl")
    calls = 0

    def simulate(*_):
        nonlocal calls
        calls += 1
        texts = (["bad", "bad"] if calls % 2 else ["<think>x</think><code>ok</code>", "bad"])
        return [3, 4], [[5, 2], [6, 7, 2]], texts

    def check(pairs, **_):
        return [SimpleNamespace(reward=1.3 if text.startswith("<think>") else -0.5,
                                success=text.startswith("<think>"), compiled=text.startswith("<think>"),
                                format_ok=text.startswith("<think>")) for _, text in pairs]

    monkeypatch.setattr(rlvr, "sample_group", simulate)
    monkeypatch.setattr(rlvr, "verify_batch", check)
    optimizer = make_optimizer(model, args)
    before = model.lm_head.weight.detach().clone()
    device = torch.device("cpu")
    for step in range(3):
        candidates, metrics = rlvr.collect_candidates(model, tokenizer, pool, traces, args, device, False, "A")
        assert metrics["retained_groups"] == 1 and metrics["sampled_groups"] == 2
        assert metrics["tier2_added"] == int(step == 0)
        update = rlvr.update_policy(model, tokenizer, optimizer, candidates, args, device, False)
        traces.commit(step+1)
        assert update["update_tokens"] == 5 and update["entropy"] > 0
        assert torch.isfinite(torch.tensor(update["loss"]))
    assert not torch.equal(before, model.lm_head.weight)
    assert len(traces.seen) == 1
    args.max_attempts = 1
    candidates, metrics = rlvr.collect_candidates(model, tokenizer, pool, traces, args, device, False, "A")
    assert candidates == [] and metrics["retained_groups"] == 0
