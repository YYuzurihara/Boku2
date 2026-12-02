"""Compare greedy generation from a native checkpoint and its f32 GGUF export."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import torch

from boku2.data.generator import generate_problem
from boku2.inference import load_policy
from boku2.tokenizer.train_bpe import format_prompt


def llama_paths(llama_dir=None, llama_build=None):
    src = Path(llama_dir or os.environ.get("BOKU2_LLAMA_DIR", "third_party/llama.cpp")).resolve()
    build = Path(llama_build or os.environ.get("BOKU2_LLAMA_BUILD", src / "build")).resolve()
    return src, build / "bin"


def compile_probe(output, src, lib):
    subprocess.run([
        os.environ.get("CXX", "c++"), "-std=c++17", str(Path(__file__).with_name("llama_probe.cpp")),
        "-I", str(src / "include"), "-I", str(src / "ggml/include"), "-L", str(lib),
        f"-Wl,-rpath,{lib}", "-lllama", "-o", str(output),
    ], check=True)


def probe_model(executable, gguf, requests, max_new_tokens=0):
    packet = bytearray()
    for op, text in requests:
        data = text.encode("utf-8")
        packet.extend(f"{op} {len(data)}\n".encode() + data)
    run = subprocess.run([str(executable), str(gguf), str(max_new_tokens)], input=packet,
                         stdout=subprocess.PIPE, check=True)
    rows = run.stdout.decode("ascii").splitlines()
    if len(rows) != len(requests):
        raise RuntimeError(f"llama.cpp returned {len(rows)} rows for {len(requests)} requests")
    return [list(map(float if op == "L" else int, row.split())) for (op, _), row in zip(requests, rows)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("--llama-dir", type=Path)
    parser.add_argument("--llama-build", type=Path)
    prompt = parser.add_mutually_exclusive_group()
    prompt.add_argument("--prompt-file", type=Path, help="raw specification and Rust signature")
    prompt.add_argument("--index", type=int, default=0, help="held-out synthetic problem index")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--level", type=int, choices=range(1, 5))
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.prompt_file:
        spec = args.prompt_file.read_text(encoding="utf-8").strip()
        name = str(args.prompt_file)
    else:
        task = generate_problem(args.index, "test", args.seed, args.level)
        spec, name = task.prompt, task.id
    text = format_prompt(spec)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    native, tokenizer = load_policy(args.checkpoint, args.tokenizer, "cpu")
    tokens = tokenizer.encode(text)
    steps = min(args.max_new_tokens, native.config.max_position_embeddings - len(tokens))
    if steps <= 0:
        parser.error("prompt fills the model context")
    expected = native.generate(torch.tensor([tokens]), steps, tokenizer.eos_id, temperature=0)[0].tolist()
    with tempfile.TemporaryDirectory() as build:
        executable = Path(build) / "llama_probe"
        compile_probe(executable, *llama_paths(args.llama_dir, args.llama_build))
        prompt_ids, actual = probe_model(executable, args.gguf, [("T", text), ("G", text)], steps)
    if prompt_ids != tokens:
        raise SystemExit(f"prompt tokenization differs for {name}")
    if expected != actual:
        i = next((i for i, (a, b) in enumerate(zip(expected, actual)) if a != b),
                 min(len(expected), len(actual)))
        raise SystemExit(f"greedy generation differs at token {i}: native={expected[i:i+1]}, llama={actual[i:i+1]}")
    print(json.dumps(dict(problem=name, prompt_tokens=len(tokens), matching_generated_tokens=len(actual),
                          completion=tokenizer.decode(actual)), ensure_ascii=False))


if __name__ == "__main__":
    main()
