"""Generate a continuation from a Qwen3 model on CUDA."""

import argparse
import sys
import time
from typing import TYPE_CHECKING, cast

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from autoregressive_sampling import autoregressive_sampling
from speculative_sampling import speculative_sampling

if TYPE_CHECKING:
    from transformers import Qwen3ForCausalLM


def main() -> None:
    """Run the requested sampler and print the continuation and token rate."""
    parser = argparse.ArgumentParser(description='Speculative Sampling')
    parser.add_argument('--method', default='speculative', help='Sampling method (autoregressive / speculative)')
    parser.add_argument('--prompt', required=True, help='Input prompt')
    parser.add_argument('--max_new_tokens', type=int, required=True, help='Maximum number of new tokens')
    parser.add_argument('--target_model', default='Qwen/Qwen3-14B', help='Target Qwen3 model')
    parser.add_argument('--draft_model', help='Draft Qwen3 model')
    parser.add_argument('--temperature', default=0, type=float, help='Temperature')
    parser.add_argument(
        '--cuda-graphs', action='store_true',
        help='Capture decode stages for either method; prefill stays eager',
    )
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error('--max_new_tokens must be positive')
    if not torch.cuda.is_available():
        parser.error('FlashAttention requires a supported CUDA GPU')
    if args.method not in ('speculative', 'autoregressive'):
        print('Method should be either autoregressive / speculative')
        return

    use_draft = args.method == 'speculative'
    if use_draft and args.draft_model is None:
        print('Draft model should be specified for Speculative Sampling')
        sys.exit(1)

    print('Using target model:', args.target_model)
    if use_draft:
        print('Using draft model:', args.draft_model)

    device = 'cuda'
    target_model = cast(
        'Qwen3ForCausalLM',
        AutoModelForCausalLM.from_pretrained(args.target_model, dtype='auto', device_map={'': device}),
    )
    draft_model = None
    if use_draft:
        draft_model = cast(
            'Qwen3ForCausalLM',
            AutoModelForCausalLM.from_pretrained(args.draft_model, dtype='auto', device_map={'': device}),
        )
    tokenizer = AutoTokenizer.from_pretrained(args.target_model)
    if use_draft:
        draft_tokenizer = AutoTokenizer.from_pretrained(args.draft_model)
        if tokenizer.get_vocab() != draft_tokenizer.get_vocab():
            raise ValueError('Target and draft tokenizers must map tokens to the same IDs')

    input_ids = tokenizer(args.prompt, return_tensors='pt').to(device).input_ids
    prompt_len = input_ids.shape[-1]
    target_len = prompt_len + args.max_new_tokens

    # Synchronize on both sides to include GPU execution in the reported rate.
    torch.cuda.synchronize()
    start_time = time.time_ns()
    if draft_model is not None:
        tokens = speculative_sampling(
            target_model, draft_model, initial_prompt_seq=input_ids, target_len=target_len,
            tokenizer=tokenizer, temperature=args.temperature, debug=False, cuda_graphs=args.cuda_graphs,
        )
        method_label = 'Speculative Sampling'
    else:
        tokens = autoregressive_sampling(
            target_model, initial_prompt_seq=input_ids, target_len=target_len,
            temperature=args.temperature, cuda_graphs=args.cuda_graphs,
        )
        method_label = 'Cached Autoregressive Sampling'
    torch.cuda.synchronize()
    elapsed = (time.time_ns() - start_time) / 1_000_000_000

    new_tokens = tokens.shape[-1] - prompt_len
    print(tokenizer.decode(tokens[0]))
    print()
    print('New tokens:', new_tokens)
    print(f'Latency ({method_label}): {new_tokens / elapsed:.2f} tok/s')


if __name__ == '__main__':
    main()
