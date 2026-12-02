"""Boku2 architecture presets and exact parameter counts."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    max_position_embeddings: int
    vocab_size: int = 16384
    rope_theta: float = 1_000_000.0
    rms_norm_eps: float = 1e-6

    def __post_init__(self):
        for name, value in vars(self).items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.head_dim % 2 or self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("RoPE requires an even head_dim and GQA requires divisible head counts")

    @classmethod
    def preset(cls, name: str, **overrides) -> ModelConfig:
        sizes = {
            "tiny": (64, 2, 4, 2, 16, 128, 1024),
            "boku2-120m": (768, 12, 12, 4, 64, 3072, 2048),
            "boku2-350m": (1024, 28, 16, 4, 64, 3072, 4096),
        }
        args = vars(cls(*sizes[name])) | overrides
        return cls(**args)

    def parameter_count(self) -> int:
        d, h = self.hidden_size, self.head_dim
        layer = 2 * d * h * (self.num_attention_heads + self.num_key_value_heads)
        layer += 3 * d * self.intermediate_size + 2 * d + 2 * h
        return self.vocab_size * d + self.num_hidden_layers * layer + d
