"""Build llama.cpp with shared libraries first; see README for the commands."""

import os

import pytest
import torch
from transformers import AutoTokenizer

from boku2.data.generator import generate_problem
from boku2.export.hf_export import export_hf
from boku2.export.to_gguf import export_gguf
from boku2.model.config import ModelConfig
from boku2.model.qwen3 import Boku2
from boku2.export.parity import compile_probe, llama_paths, probe_model
from boku2.tokenizer.train_bpe import BokuTokenizer, format_prompt


def test_gguf_tokens_and_logits(tmp_path):
    src, lib = llama_paths()
    if not list(lib.glob("libllama.so*")) and not list(lib.glob("libllama*.dylib")):
        if "BOKU2_LLAMA_DIR" in os.environ or "BOKU2_LLAMA_BUILD" in os.environ:
            pytest.fail(f"shared libllama missing in {lib}")
        pytest.skip("optional parity test requires the pinned llama.cpp shared library")
    probe = tmp_path / "gguf_probe"
    compile_probe(probe, src, lib)

    torch.manual_seed(23)
    tokenizer = BokuTokenizer.train((generate_problem(i).reference for i in range(48)), 512)
    native = Boku2(ModelConfig.preset("tiny", vocab_size=512)).eval()
    hf_dir = tmp_path / "hf"
    export_hf(native, tokenizer, hf_dir)
    hf = AutoTokenizer.from_pretrained(hf_dir)
    gguf = tmp_path / "tiny-f32.gguf"
    export_gguf(hf_dir, gguf, src)
    inputs = []
    for index in range(1000):
        task = generate_problem(index, split="eval")
        text = [task.prompt, format_prompt(task.prompt), task.completion, task.reference][index % 4]
        inputs.append(text + "\n\t    // 日本語 🦀 e\u0301\r\n")
    logit_examples = [inputs[i] for i in (0, 1, 2)]
    requests = [("T", text) for text in inputs] + [("L", text) for text in logit_examples]
    requests.append(("G", inputs[1]))
    rows = probe_model(probe, gguf, requests, max_new_tokens=10)
    for text, row in zip(inputs, rows):
        assert row == hf.encode(text)
    with torch.no_grad():
        for text, row in zip(logit_examples, rows[len(inputs):]):
            ids = torch.tensor([hf.encode(text)])
            actual = torch.tensor(row)
            torch.testing.assert_close(actual, native(ids)[0, -1], atol=1e-3, rtol=0)
        ids = torch.tensor([hf.encode(inputs[1])])
        assert native.generate(ids, 10, tokenizer.eos_id, temperature=0)[0].tolist() == rows[-1]
