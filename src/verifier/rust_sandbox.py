"""Grade generated Rust with a namespaced, network-isolated rustc and test binary."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import secrets
import selectors
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time

from ..data.generator import Problem
from ..data.test_builder import build_test_harness
from .reward import Verdict, compiled_reward
from .static_filter import BLOCKED, extract_code


class SandboxUnavailable(RuntimeError):
    """A toolchain or isolation failure must not become a model reward."""


OUTPUT_LIMIT = 64 * 1024
MEMORY_LIMIT = 512 * 1024**2
COMPILE_TIMEOUT = 3.0
RUN_TIMEOUT = 1.0


@dataclass
class _Run:
    code: int
    output: bytes
    limit: str = ""


def _limited(command, timeout, fds=()):
    """Bound combined pipe output in memory and reap the entire process group."""
    deadline = time.monotonic() + timeout
    proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, start_new_session=True, pass_fds=fds,
                            env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"})
    output, limit = bytearray(), ""
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(proc.stdout, selectors.EVENT_READ)
            while True:
                left = deadline - time.monotonic()
                if left <= 0 or not selector.select(left):
                    limit = "timeout"
                    break
                block = os.read(proc.stdout.fileno(), min(8192, OUTPUT_LIMIT + 1 - len(output)))
                if not block:
                    try:
                        proc.wait(timeout=max(0, deadline - time.monotonic()))
                    except subprocess.TimeoutExpired:
                        limit = "timeout"
                    break
                output.extend(block)
                if len(output) > OUTPUT_LIMIT:
                    limit = "output_limit"
                    break
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        proc.wait()
        proc.stdout.close()
    return _Run(proc.returncode, bytes(output[:OUTPUT_LIMIT]), limit)


@dataclass(frozen=True)
class _Environment:
    bwrap: str
    limits: str
    sysroot: Path

    def command(self, work=None):
        compile_stage = work is not None
        args = [self.bwrap, "--unshare-all", "--unshare-user", "--unshare-net", "--disable-userns",
                "--die-with-parent", "--new-session", "--cap-drop", "ALL", "--clearenv",
                "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "HOME", "/tmp",
                "--setenv", "TMPDIR", "/tmp", "--setenv", "LC_ALL", "C",
                "--setenv", "MALLOC_ARENA_MAX", "1",
                "--size", str(96 * 1024**2), "--tmpfs", "/tmp", "--dev", "/dev"]
        for path in ("/lib", "/lib64", "/usr/lib", "/usr/lib64"):
            if Path(path).is_dir():
                args.extend(["--ro-bind", path, path])
        if compile_stage:
            for path in ("/bin", "/usr/bin", "/usr/libexec", "/etc/alternatives"):
                if Path(path).is_dir():
                    args.extend(["--ro-bind", path, path])
            args.extend(["--ro-bind", str(self.sysroot), "/toolchain",
                         "--setenv", "LD_LIBRARY_PATH", "/toolchain/lib",
                         "--bind", str(work), "/work", "--chdir", "/work"])
        else:
            args.extend(["--chdir", "/tmp"])
        return args

    def bounded(self, args):
        # Limit children after namespace setup as well as the wrapper itself. Avoid
        # preexec_fn, which is unsafe when called from a threaded verifier pool.
        return [self.limits, f"--as={MEMORY_LIMIT}", "--core=0", "--fsize=33554432",
                "--nofile=128", "--nproc=256", "--", *args]


def _compile(env, work):
    command = env.command(work) + [
        "--", "/toolchain/bin/rustc", "--sysroot", "/toolchain", "--edition=2021",
        "--test", "-C", "opt-level=0", "-C", "debuginfo=0", "-C", "codegen-units=1",
        "-o", "/work/suite", "/work/suite.rs",
    ]
    return _limited(env.bounded(command), COMPILE_TIMEOUT)


def _execute(env, work, ncases):
    # Copy only the validated ELF file to a fresh executable tmpfs. Host /dev/shm
    # is frequently noexec. Source files and the compiler are absent at runtime.
    fd = os.open(work / "suite", os.O_NOFOLLOW | os.O_RDONLY | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= 32 * 1024**2:
            raise SandboxUnavailable("invalid rustc output file")
        command = env.command() + ["--perms", "0555", "--file", str(fd), "/suite",
                                   "--", "/suite", "--nocapture", f"--test-threads={ncases}"]
        return _limited(env.bounded(command), RUN_TIMEOUT, (fd,))
    finally:
        os.close(fd)


@lru_cache(maxsize=1)
def check_sandbox():
    if sys.platform != "linux":
        raise SandboxUnavailable("The Rust verifier requires Linux (including WSL2).")
    bwrap, prlimit, rustc = (shutil.which(c) for c in ("bwrap", "prlimit", "rustc"))
    if not (bwrap and prlimit and rustc and Path("/dev/shm").is_dir()):
        raise SandboxUnavailable("Install rustc, a C linker, bubblewrap and util-linux; mount /dev/shm.")
    sysroot = subprocess.run([rustc, "--print", "sysroot"], capture_output=True, text=True,
                             timeout=10, check=True).stdout.strip()
    env = _Environment(bwrap, prlimit, Path(sysroot).resolve())
    # Detect broken isolation, missing linker files and memory-incompatible toolchains
    # up front. A failed preflight is an infrastructure error for the entire batch.
    with tempfile.TemporaryDirectory(prefix="boku2_probe_", dir="/dev/shm") as path:
        work = Path(path)
        (work / "suite.rs").write_text('#[test] fn probe() { println!("BOKU2_OK"); }\n')
        result = _compile(env, work)
        if result.code == 0 and not result.limit:
            result = _execute(env, work, 1)
            if result.code == 0 and not result.limit and b"BOKU2_OK" in result.output:
                return env
        raise SandboxUnavailable("Rust sandbox preflight failed: " +
                                 (result.limit or result.output.decode(errors="replace")[-2500:]))


def _diagnostic(run):
    return run.output.decode("utf-8", errors="replace")[-4096:]


def _sole_public_function(code):
    from tree_sitter import Language, Parser
    import tree_sitter_rust

    root = Parser(Language(tree_sitter_rust.language())).parse(code.encode("utf-8")).root_node
    if root.has_error:
        return None
    names = []
    for item in root.named_children:
        if item.type == "function_item" and any(
            child.type == "visibility_modifier" and child.text == b"pub" for child in item.named_children
        ):
            names.append(item.child_by_field_name("name").text.decode("utf-8"))
    return names[0] if len(names) == 1 else None


def verify(problem: Problem, completion: str, phase="A") -> Verdict:
    if phase not in ("A", "B"):
        raise ValueError("phase must be A or B")
    total = len(problem.tests)
    if not 1 <= total <= 64:
        raise ValueError("a problem must carry between 1 and 64 hidden cases")
    code = extract_code(completion)
    if code is None:
        return Verdict("format_error", -0.5, False, False, 0, total)
    if BLOCKED.search(code):
        return Verdict("blocked", -1.0, True, False, 0, total)
    env = check_sandbox()
    # Count an unguessable per-case marker only after the trusted assertion returns.
    # Libtest diagnostics and candidate stdout never determine a pass by themselves.
    marker = secrets.token_hex(20)
    harness = problem.build_test_harness(marker)
    with tempfile.TemporaryDirectory(prefix="boku2_", dir="/dev/shm") as path:
        work = Path(path)
        (work / "candidate.rs").write_text(code, encoding="utf-8")
        preamble = "#![forbid(unsafe_code)]\nmod candidate;\n"
        suite = work / "suite.rs"
        suite.write_text(preamble + harness, encoding="utf-8")
        build = _compile(env, work)
        # Honor existing Rust exports (including re-exports). Only try another binding
        # when rustc reports that the original entry point is missing from the candidate.
        expected = problem.tests[0].split("(", 1)[0]
        missing_entry = f"cannot find function `{expected}` in module `super::super::candidate`".encode()
        if build.code and not build.limit and missing_entry in build.output:
            actual = _sole_public_function(code)
            if actual and actual != expected:
                harness = build_test_harness(problem, marker, candidate_name=actual)
                suite.write_text(preamble + harness, encoding="utf-8")
                build = _compile(env, work)
        if build.code or build.limit:
            return Verdict("compile_" + (build.limit or "error"), 0.1, True, False, 0, total,
                           _diagnostic(build))
        run = _execute(env, work, total)
    records = set(re.findall(rb"\|" + marker.encode() + rb":([0-9]+)\|", run.output))
    missing = tuple(i for i in range(total) if str(i).encode() not in records)
    passed = total - len(missing)
    full = passed == total and run.code == 0 and not run.limit
    status = "passed" if full else run.limit or "test_failure"
    return Verdict(status, compiled_reward(passed, total, full, phase), True, True, passed, total,
                   "" if full else _diagnostic(run).replace(marker, "case"), missing)


def verify_batch(items, phase="A", workers=None):
    items = list(items)
    if not items:
        return []
    if workers is not None and workers < 1:
        raise ValueError("workers must be positive")
    if any((code := extract_code(text)) is not None and not BLOCKED.search(code) for _, text in items):
        check_sandbox()  # Check once before starting concurrent workers.
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    n = min(len(items), workers or cpus or 1)
    with ThreadPoolExecutor(max_workers=n) as pool:
        return list(pool.map(lambda item: verify(*item, phase=phase), items))


def main():
    from ..data.generator import generate_problem
    parser = argparse.ArgumentParser(description="Benchmark the Rust verifier on distinct generated tasks.")
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    check_sandbox()
    problems = [generate_problem(i, split="test", level=1) for i in range(args.count)]
    start = time.monotonic()
    results = verify_batch([(p, p.completion) for p in problems], workers=args.workers)
    elapsed = time.monotonic() - start
    passed = sum(v.success for v in results)
    print(json.dumps({"count": len(results), "passed": passed, "seconds": round(elapsed, 3)}))
    return int(passed != len(results))


if __name__ == "__main__":
    raise SystemExit(main())
