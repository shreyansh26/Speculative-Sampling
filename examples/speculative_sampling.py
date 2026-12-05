"""Full-prefix speculative sampling for learning the algorithm."""

import math

import torch
from transformers import PreTrainedTokenizerBase

from utils import get_distribution, sample, sample_probabilities


def _render(tokens: torch.Tensor, tokenizer: PreTrainedTokenizerBase | None) -> str | list[int]:
    if tokenizer is None:
        return tokens.tolist()
    return tokenizer.decode(tokens, skip_special_tokens=True)


@torch.inference_mode()
def speculative_sampling(
    target_model: torch.nn.Module,
    draft_model: torch.nn.Module,
    initial_prompt_seq: torch.Tensor,
    target_len: int,
    tokenizer: PreTrainedTokenizerBase | None = None,
    lookahead: int = 4,
    temperature: float = 1.0,
    debug: bool = True,
) -> torch.Tensor:
    """Run Algorithm 2 from https://arxiv.org/abs/2302.01318 on one sequence.

    Both causal models should be in eval mode and share the prompt's device
    and token IDs. Each forward recomputes the full prefix. A temperature of
    zero selects greedy decoding. The target length includes the prompt.
    """
    if initial_prompt_seq.ndim != 2 or initial_prompt_seq.shape[0] != 1 or initial_prompt_seq.shape[1] == 0:
        raise ValueError('Expected one nonempty prompt of shape (1, prompt_length)')
    if not isinstance(lookahead, int) or lookahead < 1:
        raise ValueError('Lookahead must be a positive integer')
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError('Temperature must be finite and nonnegative')

    tokens = initial_prompt_seq.clone()
    while tokens.shape[1] < target_len:
        prefix_len = tokens.shape[1]
        proposal_count = min(lookahead, target_len - prefix_len)

        draft_tokens = tokens
        draft_logits = []
        for _ in range(proposal_count):
            logits = draft_model(draft_tokens, use_cache=False).logits[:, -1, :]
            draft_logits.append(logits)
            proposal = sample(logits, temperature)[None, :]
            draft_tokens = torch.cat((draft_tokens, proposal), dim=1)
        if debug:
            print(f'Proposed: {_render(draft_tokens[0, prefix_len:], tokenizer)}')

        # The final prefix logit predicts the first proposal. The final
        # proposal's logit predicts the bonus token if every proposal passes.
        target_logits = target_model(draft_tokens, use_cache=False).logits[:, prefix_len - 1:, :]
        target_probs = get_distribution(target_logits, temperature)
        draft_probs = get_distribution(torch.stack(draft_logits, dim=1), temperature)

        for offset in range(proposal_count):
            position = prefix_len + offset
            proposal_id = draft_tokens[0, position]
            p = target_probs[:, offset, :]
            q = draft_probs[:, offset, :]
            if temperature == 0:
                accepted = proposal_id == p.argmax()
            else:
                # Accept with probability min(1, p(id) / q(id)).
                target_weight = p[0, proposal_id]
                draft_weight = q[0, proposal_id]
                accepted = torch.rand_like(target_weight) * draft_weight < target_weight
            if accepted:
                continue

            # Keep the proposals before the first rejection and draw a correction.
            residual = (p - q).clamp_min(0)
            if temperature == 0:
                correction = residual.argmax(dim=-1, keepdim=True)
            else:
                correction = sample_probabilities(residual)
            tokens = torch.cat((draft_tokens[:, :position], correction), dim=1)
            break
        else:
            tokens = draft_tokens
            if tokens.shape[1] < target_len:
                bonus = sample(target_logits[:, -1, :], temperature)[None, :]
                tokens = torch.cat((tokens, bonus), dim=1)

        if debug:
            print(f'Committed: {_render(tokens[0, prefix_len:], tokenizer)}')

    return tokens


if __name__ == '__main__':
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.set_num_threads(1)
    torch.manual_seed(7)
    config = Qwen3Config(
        vocab_size=31, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    )
    target = Qwen3ForCausalLM(config).eval()
    draft = Qwen3ForCausalLM(config).eval()
    prompt = torch.tensor([[1, 5, 4]])
    print(f'Prompt: {prompt[0].tolist()}')
    output = speculative_sampling(target, draft, prompt, target_len=10, lookahead=3, temperature=0.5)
    print(f'Output: {output[0].tolist()}')
