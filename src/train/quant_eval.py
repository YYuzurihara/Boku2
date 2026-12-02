"""Compare pass@1 of BF16, Q8_0 and Q4_K_M GGUF exports on matched Rust tasks."""

import argparse
from collections import Counter
from contextlib import closing, contextmanager
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import time

from boku2.data.generator import generate_problem
from .eval import summarize
from boku2.inference import file_sha256
from boku2.tokenizer.train_bpe import format_prompt
from boku2.verifier.rust_sandbox import check_sandbox, verify


class _LocalHTTP(http.client.HTTPConnection):
    """The pinned llama-server supports private Unix sockets on the verifier host."""

    def __init__(self, path):
        super().__init__("localhost", timeout=300)
        self.path = str(path)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def _request(path, endpoint, data=None):
    with closing(_LocalHTTP(path)) as conn:
        body = None if data is None else json.dumps(data).encode()
        conn.request("GET" if data is None else "POST", endpoint, body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        result = json.loads(response.read())
        if response.status != 200:
            raise RuntimeError(f"llama-server {endpoint} returned HTTP {response.status}: {result}")
        return result


@contextmanager
def _server(binary, model, threads):
    with tempfile.TemporaryDirectory(prefix="boku2_llama_") as tmp:
        sock = Path(tmp) / "server.sock"
        log = Path(tmp) / "server.log"
        command = [str(binary.resolve()), "--model", str(model.resolve()), "--host", str(sock),
                   "--jinja", "--ctx-size", "0", "--parallel", "1", "--no-webui",
                   "--threads", str(threads), "--threads-batch", str(threads), "--n-gpu-layers", "0"]
        with log.open("wb") as stream:
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 180
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    if _request(sock, "/health").get("status") == "ok":
                        break
                except (OSError, RuntimeError):
                    pass  # No listener yet, or the model is still loading (HTTP 503).
                time.sleep(0.1)
            else:
                raise RuntimeError("llama-server failed to start:\n" + log.read_text(errors="replace")[-4000:])
            yield sock, log.read_text(errors="replace")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def _sample(sock, problem, seed, temperature, max_new_tokens):
    messages = [{"role": "user", "content": problem.prompt}]
    prompt = _request(sock, "/apply-template", {"messages": messages})["prompt"]
    if prompt != format_prompt(problem.prompt):
        raise ValueError("The embedded GGUF chat template differs from the training prompt.")
    ids = _request(sock, "/tokenize", {"content": prompt, "add_special": False, "parse_special": True})["tokens"]
    result = _request(sock, "/completion", {
        "prompt": ids, "temperature": temperature, "seed": seed, "n_predict": max_new_tokens,
        "cache_prompt": False, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0,
    })
    if result.get("truncated"):
        raise ValueError(f"Context truncation occurred for {problem.id}; reduce --max-new-tokens.")
    output = result["content"]
    thought = re.match(r"\s*<think>(.*?)</think>", output, re.S)
    thought_length = 0
    if thought:
        thought_length = len(_request(sock, "/tokenize", {"content": thought[1], "add_special": False})["tokens"])
    verdict = verify(problem, output, phase="B")
    return dict(id=problem.id, level=problem.level, template=problem.template, prompt=problem.prompt,
                prompt_token_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                generation_seed=seed, output=output, samples=1, compiled=int(verdict.compiled),
                formatted=int(verdict.format_ok), correct=int(verdict.success), think_tokens=thought_length,
                status=verdict.status, passed_tests=verdict.passed, total_tests=verdict.total,
                failed_cases=list(verdict.failed_cases), diagnostic=verdict.diagnostic,
                predicted_tokens=result["tokens_predicted"], stop_type=result["stop_type"])


def paired_summary(rows, baseline, seed):
    def keys(items):
        return [(r["id"], r["prompt_token_sha256"], r["generation_seed"]) for r in items]
    if not rows or keys(rows) != keys(baseline):
        raise ValueError("Quantization comparisons require matching tasks, tokenized prompts and sampling seeds.")
    return summarize(rows, seed, [1], baseline)


def run(args):
    models = {key: args.export / f"boku2-{suffix}.gguf" for key, suffix in
              (("BF16", "bf16"), ("Q8_0", "Q8_0"), ("Q4_K_M", "Q4_K_M"))}
    for path in (args.server, *models.values()):
        if not path.is_file():
            raise FileNotFoundError(path)
    check_sandbox()
    tasks = [generate_problem(i // len(args.levels), "test", args.seed, args.levels[i % len(args.levels)])
             for i in range(args.problems)]
    if len({p.prompt for p in tasks}) != len(tasks):
        raise ValueError("Repeated prompt in held-out evaluation")
    reports, deltas = {}, {}
    for label, model in models.items():
        with _server(args.server, model, args.threads) as (sock, log):
            info = _request(sock, "/props")
            rows = [_sample(sock, p, (args.seed + i) % (2**32 - 1), args.temperature, args.max_new_tokens)
                    for i, p in enumerate(tasks)]
        reports[label] = {
            "file": model.name, "size_bytes": model.stat().st_size, "sha256": file_sha256(model),
            "tensor_types": {name: int(n) for name, n in re.findall(r"- type\s+(\w+):\s+(\d+) tensors", log)},
            "server_build": info["build_info"], "status_counts": dict(Counter(r["status"] for r in rows)),
            **summarize(rows, args.seed, [1]), "problems": rows,
        }
        if label != "BF16":
            deltas[label] = paired_summary(rows, reports["BF16"]["problems"], args.seed)
        print(f"{label}: {sum(r['correct'] for r in rows)}/{len(tasks)} correct", flush=True)
    return dict(split="test", seed=args.seed, levels=args.levels, problem_count=len(tasks),
                samples_per_problem=1, temperature=args.temperature, max_new_tokens=args.max_new_tokens,
                cpu_threads=args.threads, gpu_layers=0, bootstrap_samples=2000, models=reports,
                paired_difference_from_bf16=deltas)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", required=True, type=Path, help="directory created by scripts/export_gguf.sh")
    build = Path(os.environ.get("BOKU2_LLAMA_BUILD", "third_party/llama.cpp/build"))
    parser.add_argument("--server", type=Path, default=build / "bin/llama-server")
    parser.add_argument("--problems", type=int, default=100)
    parser.add_argument("--levels", nargs="+", type=int, choices=range(1, 5), default=[1, 2])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 selects greedy decoding")
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if min(args.problems, args.max_new_tokens, args.threads) < 1 or args.temperature < 0:
        parser.error("Counts must be positive and temperature nonnegative.")
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
