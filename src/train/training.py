"""Shared state and sample handling for single-device training."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
import yaml

from boku2.inference import file_sha256
from boku2.model.config import ModelConfig
from boku2.model.qwen3 import Boku2
from boku2.tokenizer.train_bpe import BokuTokenizer


def parse_config(parser, argv=None):
    """Read YAML first, so explicit command-line values always override it."""
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--config", type=Path)
    probe.add_argument("--resume", type=Path)
    selection = probe.parse_known_args(argv)[0]
    path = selection.config
    parser.add_argument("--config", type=Path)
    known = {action.dest for action in parser._actions}
    if selection.resume:
        previous = load_state(selection.resume)["args"]
        parser.set_defaults(**{k: v for k, v in previous.items()
                               if k in known - {"config", "resume", "init"}})
    if path:
        with path.open(encoding="utf-8") as stream:
            options = yaml.safe_load(stream)
        if not isinstance(options, dict):
            parser.error("configuration must be a mapping")
        unknown = options.keys() - known
        if unknown:
            parser.error(f"unknown configuration fields: {sorted(unknown)}")
        parser.set_defaults(**options)
    args = parser.parse_args(argv)
    # argparse applies string conversion to string defaults but does not check
    # choices or required fields supplied via a config file.
    for action in parser._actions:
        if action.choices and getattr(args, action.dest) not in action.choices:
            parser.error(f"{action.dest} must be one of {list(action.choices)}")
    return args


def common_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path, help="Resume a checkpoint from this training stage.")
    parser.add_argument("--data", type=Path, help="Optional train-split problem JSONL.")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--examples", type=int, default=50_000,
                        help="Number of possible procedural problem indices per level without --data.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=("auto", "fp32", "bf16"), default="auto")
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--tensorboard", action=argparse.BooleanOptionalAction, default=False)
    return parser


def validate_common(args):
    if not args.output or not args.tokenizer:
        raise ValueError("--output and --tokenizer are required")
    if min(args.steps, args.save_every, args.examples) < 1:
        raise ValueError("steps, save-every and examples must be positive")
    if not 0 < args.lr or not args.grad_clip > 0 or not args.weight_decay >= 0:
        raise ValueError("check lr, grad-clip and weight-decay")


def setup(args):
    random.seed(args.seed)
    np.random.seed(args.seed % 2**32)
    torch.manual_seed(args.seed)
    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name if args.device == "auto" else args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else torch.cuda.current_device())
    automatic_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    bf16 = (args.precision == "auto" and automatic_bf16) or args.precision == "bf16"
    if device.type == "cuda" and bf16 and not torch.cuda.is_bf16_supported():
        raise ValueError("bf16 is unavailable on the selected GPU")
    return device, bf16


def autocast(device, bf16):
    return torch.autocast(device.type, dtype=torch.bfloat16) if bf16 else nullcontext()


def load_tokenizer(path):
    path = Path(path)
    return BokuTokenizer.load(path), file_sha256(path / "tokenizer.json" if path.is_dir() else path)


def load_state(path):
    # Checkpoints contain only tensors, dictionaries and primitive RNG state.
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def make_model(state, device):
    model = Boku2(ModelConfig(**state["config"]))
    model.load_state_dict(state["model"])
    return model.to(device)


def make_optimizer(model, args):
    return torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                             weight_decay=args.weight_decay)


def optimizer_step(model, optimizer, clip):
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return float(norm)


def save_state(directory, stage, step, model, optimizer, tokenizer_hash, args, *, sft_progress=None):
    numpy_kind, numpy_keys, position, has_gauss, cached = np.random.get_state()
    state = dict(stage=stage, step=step, config=asdict(model.config),
                 model=model.state_dict(), optimizer=optimizer.state_dict(),
                 tokenizer_sha256=tokenizer_hash, python_rng=random.getstate(),
                 numpy_rng=(numpy_kind, numpy_keys.tolist(), position, has_gauss, cached),
                 cpu_rng=torch.get_rng_state(), args={k: str(v) if isinstance(v, Path) else v
                                                     for k, v in vars(args).items()})
    if next(model.parameters()).is_cuda:
        state["cuda_rng"] = torch.cuda.get_rng_state()
    if sft_progress is not None:
        state["sft_progress"] = sft_progress
    with tempfile.NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as stream:
        temp = Path(stream.name)
    try:
        torch.save(state, temp)
        os.replace(temp, directory / "last.pt")
    finally:
        temp.unlink(missing_ok=True)


def restore(state, stage, tokenizer_hash, optimizer, device):
    if state["stage"] != stage or state["tokenizer_sha256"] != tokenizer_hash:
        raise ValueError("checkpoint has a different training stage or tokenizer")
    optimizer.load_state_dict(state["optimizer"])
    random.setstate(state["python_rng"])
    if "numpy_rng" in state:
        kind, keys, position, has_gauss, cached = state["numpy_rng"]
        np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached))
    torch.set_rng_state(state["cpu_rng"])
    if device.type == "cuda" and "cuda_rng" in state:
        torch.cuda.set_rng_state(state["cuda_rng"])
    return state["step"]


class TrainingLog:
    def __init__(self, args, start):
        self.directory = Path(args.output)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "metrics.jsonl"
        has_artifacts = any((self.directory / name).exists()
                            for name in ("metrics.jsonl", "last.pt", "tier2.jsonl"))
        if has_artifacts and not args.resume:
            raise ValueError("output already has a run; use --resume or a new output directory")
        if args.resume:
            checkpoint = Path(args.resume).resolve()
            if has_artifacts and checkpoint != (self.directory / "last.pt").resolve():
                raise ValueError("resume into the same run or use an empty output directory")
            for name in ("metrics.jsonl", "tier2.jsonl"):
                self._restore_log(checkpoint.parent / name, self.directory / name, start)
        config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        (self.directory / "train_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        self.writer = None
        if args.tensorboard:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(str(self.directory / "tensorboard"), purge_step=start + 1)

    @staticmethod
    def _restore_log(source, destination, start):
        if not source.exists():
            return
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                         delete=False) as output:
            temp = Path(output.name)
        try:
            with source.open(encoding="utf-8") as stream, temp.open("w", encoding="utf-8") as out:
                for line in stream:
                    try:
                        step = json.loads(line)["step"]
                    except (ValueError, KeyError):
                        break  # A crash can leave the final JSON line incomplete.
                    if step > start:
                        break
                    out.write(line)
            os.replace(temp, destination)
        finally:
            temp.unlink(missing_ok=True)

    def write(self, metrics):
        text = json.dumps(metrics, allow_nan=False)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(text + "\n")
        print(text, flush=True)
        if self.writer:
            for key, value in metrics.items():
                if key != "step" and isinstance(value, (float, int)):
                    self.writer.add_scalar(key, value, metrics["step"])

    def close(self):
        if self.writer:
            self.writer.close()


def check_gate(path, sft_path, tokenizer_hash):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if (report.get("checkpoint_sha256") != file_sha256(sft_path)
            or report.get("tokenizer_sha256") != tokenizer_hash
            or report.get("split") != "val" or set(report.get("levels", [])) != {1, 2}
            or report.get("samples_per_problem", 0) < 8 or report.get("problem_count", 0) < 2):
        raise ValueError("gate requires a validation report for this checkpoint/tokenizer on levels 1 and 2 with n >= 8")
    scores = report["metrics"]
    if not (0.15 < scores["pass@8"] <= 1 and 0.95 < scores["format_rate"] <= 1):
        raise ValueError("Stage 2 requires validation pass@8 > 0.15 and format_rate > 0.95")
    return report["checkpoint_sha256"]
