"""Learn a byte-level BPE with the Qwen2 pre-tokenization rules used by llama.cpp."""

import argparse
import itertools
import json
import tempfile
from pathlib import Path

from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers, trainers


QWEN2_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
PAD, IM_START, EOS = "<|endoftext|>", "<|im_start|>", "<|im_end|>"
CONTROL = [PAD, IM_START, EOS, "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>"]
TAGS = ["<think>", "</think>", "<code>", "</code>"]
CHAT_TEMPLATE = Path(__file__).with_name("chat_template.jinja").read_text(encoding="utf-8")


def format_prompt(spec: str) -> str:
    return f"{IM_START}user\n{spec}{EOS}\n{IM_START}assistant\n"


def format_completion(thought: str, code: str) -> str:
    return f"<think>\n{thought}\n</think>\n\n<code>\n{code}\n</code>{EOS}"


def _backend():
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(QWEN2_PATTERN), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    backend.decoder = decoders.ByteLevel()
    return backend


def _type_declarations(count):
    """Additional procedural Rust for small corpora that exhaust their merge candidates."""
    operations = "Min Max Mean Sum Count Parse Find Sort Group Map Filter Zip Fold Check Scan".split()
    qualities = "Sparse Dense Nested Shared Ordered Sorted Unique Even Odd Empty Last First".split()
    values = "Node Path Edge Tree Graph Text Byte Token Cell Row Index Item Range Entry".split()
    containers = "Set Map Buffer List Stack Queue Table Store Iterator Cursor".split()
    for parts in itertools.islice(itertools.product(operations, qualities, values, containers), count):
        yield f"pub struct {''.join(parts)}(pub usize);\n"


class BokuTokenizer:
    def __init__(self, backend: Tokenizer):
        self.backend = backend
        for token in CONTROL + TAGS:
            if backend.token_to_id(token) is None:
                raise ValueError(f"required token missing: {token}")
        self.pad_id = backend.token_to_id(PAD)
        self.eos_id = backend.token_to_id(EOS)

    @property
    def vocab_size(self):
        return self.backend.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        return self.backend.encode(text, add_special_tokens=False).ids

    def decode(self, ids, *, skip_special_tokens=False) -> str:
        return self.backend.decode(list(ids), skip_special_tokens=skip_special_tokens)

    @classmethod
    def train(cls, texts, vocab_size=16384):
        if vocab_size < 256 + len(CONTROL) + len(TAGS):
            raise ValueError("vocab_size must fit all 256 bytes and the ChatML/FIM tokens")
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size - len(TAGS), min_frequency=1, special_tokens=CONTROL,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False,
        )
        backend = _backend()
        # Replay a streaming corpus only when it has too few distinct possible merges.
        with tempfile.SpooledTemporaryFile(mode="w+t", max_size=8 << 20, encoding="utf-8") as replay:
            def corpus():
                for text in texts:
                    replay.write(json.dumps(text, ensure_ascii=False) + "\n")
                    yield text

            backend.train_from_iterator(corpus(), trainer)
            if backend.get_vocab_size() < vocab_size - len(TAGS):
                replay.seek(0)
                backend = _backend()
                augmented = itertools.chain((json.loads(line) for line in replay),
                                             _type_declarations(2 * vocab_size))
                backend.train_from_iterator(augmented, trainer)
        backend.add_tokens([AddedToken(t, normalized=False, special=False) for t in TAGS])
        if backend.get_vocab_size() != vocab_size:
            raise ValueError(f"corpus supports {backend.get_vocab_size()} tokens, requested {vocab_size}")
        return cls(backend)

    @staticmethod
    def _file(path):
        path = Path(path)
        return path if path.suffix == ".json" else path / "tokenizer.json"

    def save(self, path):
        file = self._file(path)
        file.parent.mkdir(parents=True, exist_ok=True)
        self.backend.save(str(file))
        config = {
            "tokenizer_class": "PreTrainedTokenizerFast", "add_bos_token": False,
            "add_prefix_space": False, "clean_up_tokenization_spaces": False,
            "eos_token": EOS, "pad_token": PAD, "bos_token": None,
            "additional_special_tokens": [t for t in CONTROL if t not in (EOS, PAD)],
            "chat_template": CHAT_TEMPLATE,
        }
        (file.parent / "tokenizer_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(Tokenizer.from_file(str(cls._file(path))))


def training_texts(path):
    with Path(path).open(encoding="utf-8") as rows:
        for line in rows:
            if line.strip():
                row = json.loads(line)
                if row.get("split", "train") != "train":
                    raise ValueError("tokenizer training requires training-split examples")
                yield format_prompt(row["prompt"])
                yield format_completion(row.get("reasoning", ""), row["reference_solution"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--vocab-size", type=int, default=16384)
    args = parser.parse_args()
    tokenizer = BokuTokenizer.train(training_texts(args.dataset), args.vocab_size)
    tokenizer.save(args.output)
    print(f"saved {tokenizer.vocab_size} tokens to {args.output}")


if __name__ == "__main__":
    main()
