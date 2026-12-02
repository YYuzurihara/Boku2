import json
import pytest

from transformers import AutoTokenizer

from boku2.tokenizer.train_bpe import BokuTokenizer, CONTROL, EOS, QWEN2_PATTERN, TAGS, format_prompt, training_texts


def test_bytes_chat_and_saved_tokenizer(tmp_path):
    tokenizer = BokuTokenizer.train(["pub fn sum(xs: &[i64]) -> i64 { xs.iter().sum() }"], 384)
    text = "日本語 🦀 e\u0301\r\n\t    fn f(x: i64) { /* λ */ }"
    assert tokenizer.decode(tokenizer.encode(text)) == text
    for token in CONTROL + TAGS:
        assert len(tokenizer.encode(token)) == 1
    assert tokenizer.decode(tokenizer.encode("<code>X</code>" + EOS), skip_special_tokens=True) == "<code>X</code>"
    tokenizer.save(tmp_path)
    assert len(AutoTokenizer.from_pretrained(tmp_path)) == tokenizer.vocab_size == 384
    rules = json.loads((tmp_path / "tokenizer.json").read_text())
    split, byte = rules["pre_tokenizer"]["pretokenizers"]
    assert split["pattern"]["Regex"] == QWEN2_PATTERN and split["behavior"] == "Isolated"
    assert byte["type"] == "ByteLevel" and not byte["add_prefix_space"] and not byte["use_regex"]
    assert rules["normalizer"] is None and rules["decoder"]["type"] == "ByteLevel"
    hf = AutoTokenizer.from_pretrained(tmp_path)
    turn = hf.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False)
    assert turn == format_prompt(text)
    assert hf.encode(turn) == BokuTokenizer.load(tmp_path).encode(turn)


def test_exact_production_vocabulary_from_a_small_corpus():
    tokenizer = BokuTokenizer.train(["pub fn main() {}"])
    assert tokenizer.vocab_size == 16384


def test_training_corpus_keeps_reasoning_and_excludes_hidden_cases(tmp_path):
    row = dict(prompt="spec", reference_solution="fn answer() {}", reasoning="use a match",
               test_harness="HIDDEN_CASE", split="train")
    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps(row), encoding="utf-8")
    text = "".join(training_texts(path))
    assert row["reasoning"] in text and row["test_harness"] not in text
    path.write_text(json.dumps(row | {"split": "test"}), encoding="utf-8")
    with pytest.raises(ValueError, match="training-split"):
        list(training_texts(path))
