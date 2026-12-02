import torch
from transformers import AutoModelForCausalLM

from boku2.export.hf_export import export_hf
from boku2.model.config import ModelConfig
from boku2.model.qwen3 import Boku2
from boku2.tokenizer.train_bpe import BokuTokenizer


def test_preset_parameter_counts():
    # Instantiate the actual modules without allocating the large weights.
    with torch.device("meta"):
        for name, total in [("boku2-120m", 116412672), ("boku2-350m", 354480640)]:
            config = ModelConfig.preset(name)
            model = Boku2(config)
            assert config.parameter_count() == sum(p.numel() for p in model.parameters()) == total
            assert model.lm_head.weight is model.model.embed_tokens.weight


def test_cache_backward_and_generation():
    torch.manual_seed(21)
    model = Boku2(ModelConfig.preset("tiny", vocab_size=128))
    ids = torch.randint(0, 128, (3, 13))
    logits = model(ids)
    logits.mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    with torch.no_grad():
        cache = model.allocate_cache(3, 64)
        cached = [model.prefill(ids[:, :4], cache)]
        for t in range(4, ids.size(1)):
            cached.append(model.decode(ids[:, t:t + 1], torch.tensor([t]), cache))
        torch.testing.assert_close(torch.cat(cached, dim=1), logits[:, 3:], atol=1e-5, rtol=0)
        prefix = ids[:, :3]
        generated = model.generate(prefix, max_new_tokens=7, eos_token_id=127, temperature=0)
        alive = torch.ones(3, dtype=torch.bool)
        for j in range(generated.size(1)):
            expected = model(prefix)[:, -1].argmax(-1)
            torch.testing.assert_close(generated[alive, j], expected[alive])
            prefix = torch.cat((prefix, generated[:, j:j + 1]), dim=1)
            alive &= generated[:, j] != 127


def test_hugging_face_logits_and_keys(tmp_path):
    torch.manual_seed(22)
    tokenizer = BokuTokenizer.train(["pub fn sum() {}"], 320)
    # Explicit projection width differs from the embedding width, as allowed by Qwen3.
    model = Boku2(ModelConfig.preset("tiny", vocab_size=320, head_dim=12)).eval()
    export_hf(model, tokenizer, tmp_path)
    hf, info = AutoModelForCausalLM.from_pretrained(tmp_path, output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    ids = torch.randint(0, 320, (2, 31))
    with torch.no_grad():
        torch.testing.assert_close(hf(ids).logits, model(ids), atol=1e-4, rtol=0)
