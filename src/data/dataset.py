"""Training problem pools, assistant targets and block-causal sequence packing."""

import random

import torch

from .generator import generate_problem, load_jsonl


class ProblemPool:
    def __init__(self, path, size, seed):
        self.rows = list(load_jsonl(path)) if path else None
        self.size = len(self.rows) if self.rows is not None else size
        self.seed = seed
        if not self.size:
            raise ValueError("empty problem pool")
        if self.rows is not None:
            if any(row.split != "train" for row in self.rows):
                raise ValueError("only train-split problems may enter training")
            self.by_level = {
                level: [row for row in self.rows if row.level <= level]
                for level in range(1, 5)
            }

    def sample(self, max_level=4):
        if self.rows is None:
            level = random.randint(1, max_level)
            return generate_problem(random.randrange(self.size), split="train", seed=self.seed, level=level)
        available = self.by_level[max_level]
        if not available:
            raise ValueError(f"training data has no examples of level 1–{max_level}")
        return random.choice(available)


def shifted_batch(rows, pad, device):
    """Build causal targets. Predict the first answer token from the last prompt token."""
    if not rows or any(not prompt or not response for prompt, response in rows):
        raise ValueError("each row needs a nonempty prompt and response")
    width = max(len(prompt) + len(response) - 1 for prompt, response in rows)
    inputs = torch.full((len(rows), width), pad, dtype=torch.long)
    labels = torch.full_like(inputs, -100)
    for i, (prompt, response) in enumerate(rows):
        full = prompt + response
        inputs[i, :len(full)-1] = torch.tensor(full[:-1])
        labels[i, len(prompt)-1:len(full)-1] = torch.tensor(response)
    return inputs.to(device), labels.to(device)


def packed_batch(rows, pad, device, capacity):
    """Pack whole examples without cross-example attention or boundary targets."""
    groups = []
    used = []
    for prompt, response in sorted(rows, key=lambda r: len(r[0]) + len(r[1]), reverse=True):
        length = len(prompt) + len(response) - 1
        if length > capacity:
            raise ValueError("sample exceeds packing capacity")
        slot = next((i for i, total in enumerate(used) if total + length <= capacity), None)
        if slot is None:
            slot = len(groups)
            groups.append([])
            used.append(0)
        groups[slot].append((prompt, response))
        used[slot] += length
    if len(groups) == len(rows):
        inputs, labels = shifted_batch(rows, pad, device)
        return inputs, labels, None
    width = max(used)
    inputs = torch.full((len(groups), width), pad, dtype=torch.long)
    labels = torch.full_like(inputs, -100)
    segments = torch.full_like(inputs, -1)
    for i, group in enumerate(groups):
        offset = 0
        for segment, (prompt, response) in enumerate(group):
            stop = offset + len(prompt) + len(response) - 1
            inputs[i, offset:stop] = torch.tensor((prompt + response)[:-1])
            labels[i, offset+len(prompt)-1:stop] = torch.tensor(response)
            segments[i, offset:stop] = segment
            offset = stop
    segments = segments.to(device)
    causal = torch.ones((width, width), dtype=torch.bool, device=device).tril()
    mask = (segments[:, :, None] == segments[:, None, :]) & causal
    return inputs.to(device), labels.to(device), mask[:, None, :, :]
