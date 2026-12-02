"""KV-cache allocation, prompt prefill and compiled batched autoregressive decoding."""

from __future__ import annotations

import torch
from torch import Tensor


LayerCache = tuple[Tensor, Tensor]


class CachedGeneration:
    """Inference methods for a decoder providing _logits(ids, positions, cache, mask)."""

    def allocate_cache(self, batch: int, capacity: int) -> list[LayerCache]:
        c = self.config
        param = self.model.embed_tokens.weight
        dtype = param.dtype
        if torch.is_autocast_enabled(param.device.type):
            dtype = torch.get_autocast_dtype(param.device.type)
        shape = (batch, c.num_key_value_heads, capacity, c.head_dim)
        def buffer():
            return torch.zeros(shape, dtype=dtype, device=param.device)
        return [(buffer(), buffer()) for _ in self.model.layers]

    def prefill(self, prompt: Tensor, cache: list[LayerCache]) -> Tensor:
        positions = torch.arange(prompt.size(1), device=prompt.device)
        return self._logits(prompt, positions, cache, last_only=True)

    def decode(self, token: Tensor, position: Tensor, cache: list[LayerCache]) -> Tensor:
        """One new token per row. The mask hides the unused part of the static cache."""
        indices = torch.arange(cache[0][0].size(2), device=token.device)
        mask = indices[None, :] <= position[:, None]
        return self._logits(token, position, cache, mask=mask)

    @torch.no_grad()
    def generate(self, input_ids: Tensor, max_new_tokens: int, eos_token_id: int,
                 temperature: float = 1.0, top_p: float = 1.0,
                 generator: torch.Generator | None = None, compile_decode: bool | None = None) -> Tensor:
        """Generate only completion IDs. All prompt rows must be unpadded and equally long."""
        if input_ids.ndim != 2 or min(input_ids.shape) == 0:
            raise ValueError("generation requires a nonempty batch of nonempty prompts")
        if temperature < 0 or not 0 < top_p <= 1 or not 0 <= eos_token_id < self.config.vocab_size:
            raise ValueError("invalid temperature, top_p or EOS")
        batch, prompt_len = input_ids.shape
        length = prompt_len + max_new_tokens
        if max_new_tokens < 0 or length > self.config.max_position_embeddings:
            raise ValueError("requested generation exceeds the model context")
        if max_new_tokens == 0:
            return input_ids[:, :0]
        capacity = min(self.config.max_position_embeddings, ((length + 127) // 128) * 128)
        cache = self.allocate_cache(batch, capacity)
        logits = self.prefill(input_ids, cache)
        decode = self.decode
        if compile_decode is None:
            compile_decode = input_ids.is_cuda
        if compile_decode:
            if self._compiled_decode is None:
                self._compiled_decode = torch.compile(self.decode, fullgraph=True)
            decode = self._compiled_decode
        finished = torch.zeros(batch, dtype=torch.bool, device=input_ids.device)
        tokens = []
        position = torch.tensor([prompt_len], device=input_ids.device)
        for step in range(max_new_tokens):
            scores = logits[:, -1].float()
            if temperature == 0:
                token = scores.argmax(-1, keepdim=True)
            else:
                probs = (scores / temperature).softmax(-1)
                if top_p < 1:
                    ordered, indices = probs.sort(dim=-1, descending=True)
                    ordered = ordered.masked_fill(ordered.cumsum(-1) - ordered >= top_p, 0)
                    probs = torch.zeros_like(probs).scatter_(-1, indices, ordered)
                token = torch.multinomial(probs, 1, generator=generator)
            token = token.masked_fill(finished[:, None], eos_token_id)
            tokens.append(token)
            finished |= token.squeeze(-1) == eos_token_id
            if step + 1 == max_new_tokens or finished.all():
                break
            logits = decode(token, position, cache)
            position = position + 1
        return torch.cat(tokens, dim=1)
