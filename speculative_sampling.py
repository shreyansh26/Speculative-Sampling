from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from cuda_graphs import capture_cuda_graphs
from qwen3_cache import Qwen3Cache, kv_splits_for_prompt, validate_request
from utils import get_distribution, sample, sample_probabilities

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase, Qwen3ForCausalLM


class SpeculativeDecoder:
    """Batch-one stages sharing fixed buffers and device-resident decoding state.

    After prefill or append, if another round will run, let L be the committed
    token count. The committed sequence is tokens[:, :L], the target KV
    prefix is tokens[:, :L-1], and the draft KV prefix is tokens[:, :L-2].
    Slice ends are exclusive. The next draft forward consumes the last two
    committed tokens. Verify consumes the last committed token and the proposals.
    Call prefill once, then draft, verify, and append in that order.
    """

    def __init__(
        self,
        target_model: Qwen3ForCausalLM,
        draft_model: Qwen3ForCausalLM,
        initial_prompt_seq: torch.Tensor,
        target_len: int,
        lookahead: int = 3,
        temperature: float = 1.0,
        cuda_graphs: bool = False,
        max_seq_len: int | None = None,
    ) -> None:
        """Allocate reusable buffers for sequential requests.

        Args:
            target_model: Qwen3 verifier in eval mode on the prompt's CUDA device.
            draft_model: Qwen3 proposer with the same token IDs, device, and eval mode.
            initial_prompt_seq: Nonempty long token IDs shaped `(1, prompt_length)`.
            target_len: Total output length, including the prompt.
            lookahead: Number of proposals per speculative round.
            temperature: Positive sampling temperature, or zero for greedy decoding.
            cuda_graphs: Capture draft, verify, and append for each KV split count.
            max_seq_len: Maximum committed length. Defaults to `target_len`.
        """
        self.max_seq_len = target_len if max_seq_len is None else max_seq_len
        validate_request(target_model, initial_prompt_seq, target_len, temperature, self.max_seq_len)
        validate_request(draft_model, initial_prompt_seq, target_len, temperature, self.max_seq_len)
        if target_model.config.vocab_size != draft_model.config.vocab_size:
            raise ValueError('Target and draft must have the same vocabulary size')
        if not isinstance(lookahead, int) or lookahead < 1:
            raise ValueError('Lookahead must be a positive integer')
        if target_len <= initial_prompt_seq.shape[1]:
            raise ValueError('A decoder needs at least one new token to generate')

        self.prompt = torch.empty((1, self.max_seq_len), dtype=torch.long, device=initial_prompt_seq.device)
        self.prompt_length = initial_prompt_seq.shape[1]
        self.prompt[:, :self.prompt_length].copy_(initial_prompt_seq)
        self.target_len = target_len
        self.lookahead = lookahead
        self.temperature = temperature
        self.cuda_graphs = cuda_graphs
        self.graphs: dict[str, torch.cuda.CUDAGraph] = {}
        self.graph_cache: dict[int, dict[str, torch.cuda.CUDAGraph]] = {}
        self.capturing = False
        self.capture_seconds = 0.0
        # A full block can extend beyond the output budget before append clips it.
        capacity = self.max_seq_len + self.lookahead
        self.target = Qwen3Cache(target_model, capacity)
        self.proposer = Qwen3Cache(draft_model, capacity)
        device = self.prompt.device
        self.tokens = torch.zeros((1, capacity), dtype=torch.long, device=device)
        self.tokens[:, :self.prompt_length].copy_(initial_prompt_seq)
        self.length = torch.tensor(self.prompt_length, device=device)
        self.stop_length = torch.tensor(target_len, device=device)
        self.accepted = torch.zeros((), dtype=torch.long, device=device)
        self.block = torch.zeros((1, self.lookahead + 1), dtype=torch.long, device=device)
        self.commit_tokens = torch.zeros_like(self.block)
        self.draft_input = torch.zeros((1, 2), dtype=torch.long, device=device)
        self.draft_probs: torch.Tensor | None = None
        if self.temperature != 0:
            self.draft_probs = torch.zeros(
                (1, self.lookahead + 1, draft_model.config.vocab_size),
                dtype=torch.float32, device=device,
            )
        self.block_offsets = torch.arange(self.lookahead + 1, device=device)[None, :]
        self.catchup_offsets = torch.tensor([[-2, -1]], device=device)

    @torch.inference_mode()
    def prefill(self) -> None:
        """Reset request state, sample the first token, and prepare the draft KV."""
        splits = kv_splits_for_prompt(self.prompt_length)
        # During decoding, FlashAttention processes this many KV cache chunks in parallel.
        self.target.num_splits = self.proposer.num_splits = splits
        # capture_stages() caches CUDA graphs by split count for prefill to reuse.
        self.graphs = self.graph_cache.get(splits, {}) if self.cuda_graphs else {}
        self.accepted.zero_()
        prompt = self.prompt[:, :self.prompt_length]
        self.tokens[:, :self.prompt_length].copy_(prompt)
        logits = self.target.forward(prompt, prefill=True)[:, -1, :]
        self.tokens[:, self.prompt_length:self.prompt_length + 1].copy_(
            sample(logits, self.temperature)
        )
        self.length.fill_(self.prompt_length + 1)
        self.stop_length.fill_(self.target_len)
        if self.prompt_length + 1 < self.target_len:
            # Fill the kv cache but skip the final LM head (logit computation)
            self.proposer.forward(prompt, prefill=True, logits_to_keep=None)
            # Rewind the draft KV cursor to before the last prompt token.
            # The first draft step processes it alongside the token sampled by the target.
            self.proposer.rewind(self.length - 2)

    @torch.inference_mode()
    def draft(self) -> None:
        """Fill the verification block with the pending token and draft proposals."""
        if self.graphs:
            self.graphs['draft'].replay()
            return
        # Copy the last two committed token IDs from self.tokens into self.draft_input.
        # Add [-2, -1] to the committed length to get their absolute positions.
        torch.gather(self.tokens, 1, self.length + self.catchup_offsets, out=self.draft_input)
        # The block holds the pending token in slot 0, followed by the draft proposals.
        # verify() scores each proposal using the target logits from the preceding slot.
        self.block[:, :1].copy_(self.draft_input[:, -1:])
        for step in range(self.lookahead):
            # Catch up both committed tokens on the first step, then feed each new proposal.
            inputs = self.draft_input if step == 0 else self.draft_input[:, -1:]
            logits = self.proposer.forward(inputs)[:, -1, :]
            if self.temperature == 0:
                token = logits.argmax(dim=-1, keepdim=True)
            else:
                assert self.draft_probs is not None
                probs = get_distribution(logits, self.temperature)
                # Verification uses the draft distribution for acceptance and correction.
                self.draft_probs[:, step, :].copy_(probs)
                token = sample_probabilities(probs)
            self.block[:, step + 1:step + 2].copy_(token)
            self.draft_input[:, -1:].copy_(token)

    @torch.inference_mode()
    def verify(self) -> None:
        """Accept a prefix and choose a correction or an all-accepted bonus token."""
        if self.graphs:
            self.graphs['verify'].replay()
            return
        # Keep logits at every position, including the final row for the bonus token.
        logits = self.target.forward(self.block, logits_to_keep=0)
        proposals = self.block[:, 1:]
        # cumprod() stays zero from the first rejection onward, so summing counts
        # the accepted prefix. Example: [1, 1, 0, 1] -> [1, 1, 0, 0] -> 2.
        if self.temperature == 0:
            target_tokens = logits.argmax(dim=-1)
            matches = target_tokens[:, :-1] == proposals
            self.accepted.copy_(matches.long().cumprod(dim=-1).sum())
            # The prefix length indexes the first rejection or the bonus position.
            replacement = target_tokens.gather(1, self.accepted.view(1, 1))
        else:
            draft_probs = self.draft_probs
            assert draft_probs is not None
            target_probs = get_distribution(logits, self.temperature)
            proposal_indices = proposals.unsqueeze(-1)
            # Look up each proposed token's probability under both models.
            target_weights = target_probs[:, :-1, :].gather(-1, proposal_indices).squeeze(-1)
            draft_weights = draft_probs[:, :-1, :].gather(-1, proposal_indices).squeeze(-1)
            # Accept with probability min(1, target / draft), without dividing.
            matches = torch.rand_like(target_weights) * draft_weights < target_weights
            self.accepted.copy_(matches.long().cumprod(dim=-1).sum())
            next_position = self.accepted.view(1)
            # Sample from the positive part of target minus draft at the first rejection.
            # At the bonus position the draft row is zero, leaving the target distribution.
            residual = target_probs.index_select(1, next_position) - draft_probs.index_select(1, next_position)
            replacement = sample_probabilities(residual[:, 0, :].clamp_min(0))
        self.commit_tokens[:, :-1].copy_(proposals)
        # Place the correction or bonus immediately after the accepted proposals.
        self.commit_tokens.scatter_(1, self.accepted.view(1, 1), replacement)

    @torch.inference_mode()
    def append(self) -> None:
        """Commit the verified prefix and rewind both KV cursors for the next round."""
        if self.graphs:
            self.graphs['append'].replay()
            return
        # Scatter the whole commit_tokens buffer, including any unused slots.
        # Advance the logical length by accepted + 1, capped at the output limit.
        self.tokens.scatter_(1, self.length + self.block_offsets, self.commit_tokens)
        self.length.add_(self.accepted + 1).clamp_(max=self.stop_length)
        # Next round, the target starts at the correction or bonus token.
        # The proposer also feeds the preceding token, which it may have only predicted.
        self.target.rewind(self.length - 1)
        self.proposer.rewind(self.length - 2)

    @torch.inference_mode()
    def capture_stages(self) -> None:
        """Capture once after eager prefill; preserve its KV prefix and RNG state."""
        if self.graphs:
            return
        device = self.tokens.device
        if device.type != 'cuda':
            raise ValueError('CUDA graph capture requires CUDA')
        if not self.target.is_initialized:
            raise ValueError('Prefill before capturing decode stages')
        if self.length.item() >= self.target_len:
            return
        length = self.length.clone()

        def restore() -> None:
            self.length.copy_(length)
            self.target.rewind(length - 1)
            self.proposer.rewind(length - 2)
            self.accepted.zero_()

        self.capturing = True
        try:
            self.graphs, seconds = capture_cuda_graphs(
                {name: getattr(self, name) for name in ('draft', 'verify', 'append')},
                restore, device,
            )
            self.graph_cache[self.target.num_splits] = self.graphs
            self.capture_seconds += seconds
        finally:
            self.capturing = False

    @torch.inference_mode()
    def generate(
        self,
        initial_prompt_seq: torch.Tensor | None = None,
        tokenizer: PreTrainedTokenizerBase | None = None,
        debug: bool = False,
        target_len: int | None = None,
    ) -> torch.Tensor:
        """Generate a fresh sequence using the decoder's existing buffers.

        Args:
            initial_prompt_seq: Replacement prompt IDs, or the stored prompt if omitted.
            tokenizer: Tokenizer used to render debug output.
            debug: Print the proposals and committed continuation for each round.
                Requires a tokenizer when speculative rounds run.
            target_len: Total sequence length, or the current target if omitted.

        Returns:
            A copy of the prompt plus generated IDs. The full prompt is returned
            if it already meets the requested length.
        """
        target_len = self.target_len if target_len is None else target_len
        prompt = self.prompt[:, :self.prompt_length] if initial_prompt_seq is None else initial_prompt_seq
        validate_request(self.target.model, prompt, target_len, self.temperature, self.max_seq_len)
        self.target_len = target_len
        if initial_prompt_seq is not None:
            self.prompt_length = initial_prompt_seq.shape[1]
            self.prompt[:, :self.prompt_length].copy_(initial_prompt_seq)
        if target_len <= self.prompt_length:
            return self.prompt[:, :self.prompt_length].clone()
        self.prefill()
        length = self.prompt_length + 1
        if self.cuda_graphs and length < self.target_len and not self.graphs:
            self.capture_stages()
        while length < self.target_len:
            start = length
            self.draft()
            self.verify()
            self.append()
            # Completion checks and text decoding stay outside the captured stages.
            length = int(self.length.item())
            if debug:
                assert tokenizer is not None, 'Debug output requires a tokenizer'
                proposals = tokenizer.decode(self.block[0, 1:], skip_special_tokens=True)
                print(f'Possible continuations: {proposals}')
                committed = tokenizer.decode(self.tokens[0, start:length], skip_special_tokens=True)
                print(f'Accepted continuations: {committed}')
        return self.tokens[:, :self.target_len].clone()


@torch.inference_mode()
def speculative_sampling(
    target_model: Qwen3ForCausalLM,
    draft_model: Qwen3ForCausalLM,
    initial_prompt_seq: torch.Tensor,
    target_len: int,
    tokenizer: PreTrainedTokenizerBase | None,
    lookahead: int = 3,
    temperature: float = 1.0,
    debug: bool = True,
    cuda_graphs: bool = False,
) -> torch.Tensor:
    """Generate one sequence with fresh target and draft KV caches.

    Args:
        target_model: Qwen3 verifier in eval mode on the prompt's CUDA device.
        draft_model: Qwen3 proposer with the same token IDs, device, and eval mode.
        initial_prompt_seq: Nonempty long token IDs shaped `(1, prompt_length)`.
        target_len: Total sequence length. If the prompt is longer, return it in full.
        tokenizer: Tokenizer used for debug output. Can be None in silent mode.
        lookahead: Number of proposals per speculative round.
        temperature: Positive sampling temperature, or zero for greedy decoding.
        debug: Print the proposals and committed continuation for each round.
        cuda_graphs: Capture draft, verify, and append when the request needs them.
    """
    validate_request(target_model, initial_prompt_seq, target_len, temperature)
    if target_len <= initial_prompt_seq.shape[-1]:
        if not isinstance(lookahead, int) or lookahead < 1:
            raise ValueError('Lookahead must be a positive integer')
        return initial_prompt_seq.detach().clone()
    decoder = SpeculativeDecoder(
        target_model, draft_model, initial_prompt_seq, target_len, lookahead, temperature, cuda_graphs
    )
    return decoder.generate(tokenizer=tokenizer, debug=debug)
