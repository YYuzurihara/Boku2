"""Shaped format, compilation and hidden-test rewards."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Verdict:
    status: str
    reward: float
    format_ok: bool
    compiled: bool
    passed: int
    total: int
    diagnostic: str = ""
    failed_cases: tuple = ()

    @property
    def success(self):
        return self.status == "passed"


def compiled_reward(passed, total, full, phase):
    test_reward = (0.5 * passed / total + 0.5 * full) if phase == "A" else float(full)
    return 0.3 + test_reward
