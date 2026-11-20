from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from cuda_graphs import capture_cuda_graphs
from qwen3_cache import Qwen3Cache, kv_splits_for_prompt, validate_request
from utils import sample

if TYPE_CHECKING:
    from transformers import Qwen3ForCausalLM


class AutoregressiveDecoder:
    """Reusable eager prefill and one-token decode, optionally captured on CUDA.

    After either stage, KV covers all but the last committed token. That token
    is held in `self.token` as the input to the next decode step.
    """

    def __init__(
        self,
        model: Qwen3ForCausalLM,
        initial_prompt_seq: torch.Tensor,
        target_len: int,
        temperature: float = 1.0,
        cuda_graphs: bool = False,
        max_seq_len: int | None = None,
    ) -> None:
        """Allocate reusable buffers for sequential requests.

        Args:
            model: Qwen3 language model in eval mode on the prompt's CUDA device.
            initial_prompt_seq: Nonempty long token IDs shaped `(1, prompt_length)`.
            target_len: Total output length, including the prompt.
            temperature: Positive sampling temperature, or zero for greedy decoding.
            cuda_graphs: Capture and replay one-token decode for each KV split count.
            max_seq_len: Maximum total sequence length. Defaults to `target_len`.
        """
        self.max_seq_len = target_len if max_seq_len is None else max_seq_len
        validate_request(model, initial_prompt_seq, target_len, temperature, self.max_seq_len)
        if target_len <= initial_prompt_seq.shape[1]:
            raise ValueError('A decoder needs at least one new token to generate')
        self.prompt = torch.empty((1, self.max_seq_len), dtype=torch.long, device=initial_prompt_seq.device)
        self.prompt_length = initial_prompt_seq.shape[1]
        self.prompt[:, :self.prompt_length].copy_(initial_prompt_seq)
        self.target_len = target_len
        self.temperature = temperature
        self.cuda_graphs = cuda_graphs
        self.cache = Qwen3Cache(model, self.max_seq_len)
        self.tokens = torch.empty_like(self.prompt)
        self.token = torch.empty((1, 1), dtype=torch.long, device=self.prompt.device)
        self.length = torch.tensor(self.prompt_length, device=self.prompt.device)
        self.graphs: dict[str, torch.cuda.CUDAGraph] = {}
        self.graph_cache: dict[int, dict[str, torch.cuda.CUDAGraph]] = {}
        self.capture_seconds = 0.0

    @torch.inference_mode()
    def prefill(self) -> None:
        """Reset request state, cache the prompt, and sample the first new token."""
        self.cache.num_splits = kv_splits_for_prompt(self.prompt_length)
        self.graphs = self.graph_cache.get(self.cache.num_splits, {}) if self.cuda_graphs else {}
        prompt = self.prompt[:, :self.prompt_length]
        self.tokens[:, :self.prompt_length].copy_(prompt)
        logits = self.cache.forward(prompt, prefill=True)[:, -1, :]
        self.token.copy_(sample(logits, self.temperature))
        self.tokens[:, self.prompt_length:self.prompt_length + 1].copy_(self.token)
        self.length.fill_(self.prompt_length + 1)

    @torch.inference_mode()
    def decode(self) -> None:
        """Cache the pending token and append the next sampled token."""
        if self.graphs:
            self.graphs['decode'].replay()
            return
        logits = self.cache.forward(self.token)[:, -1, :]
        self.token.copy_(sample(logits, self.temperature))
        self.tokens.scatter_(1, self.length.view(1, 1), self.token)
        self.length.add_(1)

    @torch.inference_mode()
    def capture_decode(self) -> None:
        """Capture decode for the active split count after eager prefill."""
        if self.graphs:
            return
        device = self.tokens.device
        if device.type != 'cuda':
            raise ValueError('CUDA graph capture requires CUDA')
        if not self.cache.is_initialized:
            raise ValueError('Prefill before capturing decode')
        if self.length.item() >= self.target_len:
            return
        length = self.length.clone()
        token = self.token.clone()

        def restore() -> None:
            self.length.copy_(length)
            self.token.copy_(token)
            # The last committed token is the pending input to the next decode.
            self.cache.rewind(length - 1)

        self.graphs, seconds = capture_cuda_graphs(
            {'decode': self.decode}, restore, device,
        )
        self.graph_cache[self.cache.num_splits] = self.graphs
        self.capture_seconds += seconds

    @torch.inference_mode()
    def generate(
        self,
        initial_prompt_seq: torch.Tensor | None = None,
        target_len: int | None = None,
    ) -> torch.Tensor:
        """Generate a fresh sequence with the decoder's existing buffers.

        Args:
            initial_prompt_seq: Replacement prompt IDs, or the stored prompt if omitted.
            target_len: Total sequence length, or the current target if omitted.

        Returns:
            A copy of the prompt plus generated IDs. The full prompt is returned
            if it already meets the requested length.
        """
        target_len = self.target_len if target_len is None else target_len
        prompt = self.prompt[:, :self.prompt_length] if initial_prompt_seq is None else initial_prompt_seq
        validate_request(self.cache.model, prompt, target_len, self.temperature, self.max_seq_len)
        self.target_len = target_len
        if initial_prompt_seq is not None:
            self.prompt_length = initial_prompt_seq.shape[1]
            self.prompt[:, :self.prompt_length].copy_(initial_prompt_seq)
        if target_len <= self.prompt_length:
            return self.prompt[:, :self.prompt_length].clone()
        self.prefill()
        remaining = self.target_len - self.prompt_length - 1
        if self.cuda_graphs and remaining and not self.graphs:
            self.capture_decode()
        for _ in range(remaining):
            self.decode()
        return self.tokens[:, :self.target_len].clone()


@torch.inference_mode()
def autoregressive_sampling(
    model: Qwen3ForCausalLM,
    initial_prompt_seq: torch.Tensor,
    target_len: int,
    temperature: float = 1.0,
    cuda_graphs: bool = False,
) -> torch.Tensor:
    """Generate one sequence with a fresh autoregressive KV cache.

    Args:
        model: Qwen3 language model in eval mode on the prompt's CUDA device.
        initial_prompt_seq: Nonempty long token IDs shaped `(1, prompt_length)`.
        target_len: Total sequence length. If the prompt is longer, return it in full.
        temperature: Positive sampling temperature, or zero for greedy decoding.
        cuda_graphs: Capture one-token decode when the request needs it.
    """
    validate_request(model, initial_prompt_seq, target_len, temperature)
    prompt_len = initial_prompt_seq.shape[1]
    if target_len <= prompt_len:
        return initial_prompt_seq.detach().clone()
    decoder = AutoregressiveDecoder(model, initial_prompt_seq, target_len, temperature, cuda_graphs)
    return decoder.generate()
