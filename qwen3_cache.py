import math
from functools import lru_cache
from types import ModuleType
from typing import overload

import torch
from transformers import AttentionInterface
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention, Qwen3ForCausalLM

FLASH_ATTENTION_REVISION = '0b1e31f22cc994ed4cafd8bb09c23eefa798f24d'


def kv_splits_for_prompt(prompt_length: int) -> int:
    """Choose a fixed KV split count from `prompt_length`, measured in tokens."""
    # shortcut: H100-oriented thresholds; retune for other GPUs or long generations.
    if prompt_length < 512:
        return 1
    if prompt_length < 4096:
        return 4
    return 16


@lru_cache(maxsize=1)
def flash_attention_kernel() -> ModuleType:
    """Load and reuse the pinned FlashAttention-3 kernel module."""
    from kernels import get_kernel

    return get_kernel('kernels-community/flash-attn3', revision=FLASH_ATTENTION_REVISION)


def validate_request(
    model: Qwen3ForCausalLM,
    input_ids: torch.Tensor,
    target_len: int,
    temperature: float,
    max_seq_len: int | None = None,
) -> None:
    """Raise ValueError for requests outside the Qwen3 CUDA cache contract.

    Args:
        model: Qwen3 causal LM whose activations, device, and config are checked.
        input_ids: Nonempty long token IDs shaped `(1, prompt_length)`.
        target_len: Requested total output length, including the prompt.
        temperature: Sampling temperature, where zero selects greedy decoding.
        max_seq_len: Optional capacity that must fit both prompt and target.
    """
    if model.config.model_type != 'qwen3':
        raise ValueError('Only Qwen3 models are supported')
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError('Expected a nonempty prompt with batch size 1')
    if input_ids.dtype != torch.long:
        raise ValueError('Prompt token IDs must have dtype torch.long')
    if input_ids.device.type != 'cuda' or model.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError('FlashAttention requires CUDA with FP16 or BF16 activations (FP8 weights are supported)')
    if any(parameter.device != input_ids.device for parameter in model.parameters()):
        raise ValueError('The model and prompt must be on the same device')
    if ((input_ids < 0) | (input_ids >= model.config.vocab_size)).any():
        raise ValueError('Prompt token IDs are outside the model vocabulary')
    if not isinstance(target_len, int) or target_len < 0:
        raise ValueError('Target length must be a nonnegative integer')
    if max_seq_len is not None:
        if not isinstance(max_seq_len, int) or max_seq_len < max(target_len, input_ids.shape[1]):
            raise ValueError('Prompt and target length must fit max_seq_len')
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError('Temperature must be finite and nonnegative')
    if model.training:
        raise ValueError('Call model.eval() before sampling')
    layer_types = model.config.layer_types
    if layer_types is None or any(layer_type != 'full_attention' for layer_type in layer_types):
        raise ValueError('Only full-attention Qwen3 models are supported')
    rope_parameters = model.config.rope_parameters
    if rope_parameters is None or rope_parameters.get('rope_type') != 'default':
        raise ValueError('Only the default Qwen3 rotary embeddings are supported')


class Qwen3Cache:
    """Incremental Qwen3 forwards with fixed KV storage and a device-side cursor."""

    def __init__(self, model: Qwen3ForCausalLM, capacity: int) -> None:
        """Use `model` for forwards and reserve `capacity` tokens per KV layer.

        KV tensors are allocated lazily using each layer's actual shape and dtype.
        """
        self.model = model
        self.capacity = capacity
        num_layers = model.config.num_hidden_layers
        self.layers: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * num_layers
        self.kernel = flash_attention_kernel()
        self.num_splits = 1
        self.valid_length = torch.zeros(1, dtype=torch.int32, device=model.device)

    @property
    def is_initialized(self) -> bool:
        """Report whether a forward has initialized KV storage."""
        return self.layers[0] is not None

    @overload
    def forward(
        self, input_ids: torch.Tensor, logits_to_keep: int | torch.Tensor = 1, prefill: bool = False,
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self, input_ids: torch.Tensor, logits_to_keep: None, prefill: bool = False,
    ) -> None: ...

    def forward(
        self, input_ids: torch.Tensor, logits_to_keep: int | torch.Tensor | None = 1,
        prefill: bool = False,
    ) -> torch.Tensor | None:
        """Update KV for a block and optionally return its logits.

        Args:
            input_ids: Token IDs shaped `(1, query_length)`.
            logits_to_keep: Number of trailing positions to project, zero for all
                positions, a tensor of position indices, or None to skip the LM head.
            prefill: Start from position zero and replace the logical KV prefix.
        """
        query_length = input_ids.shape[1]
        positions = torch.arange(query_length, device=input_ids.device)
        # During decoding, position IDs continue after the valid KV prefix.
        if not prefill:
            positions.add_(self.valid_length)
        implementation = self.model.config._attn_implementation
        # Select this backend only for our forward; ordinary model calls retain theirs.
        self.model.config._attn_implementation = 'qwen3_kvcache'
        try:
            kwargs = dict(
                position_ids=positions[None, :],
                attention_mask={'full_attention': None},
                use_cache=False,
                qwen3_cache=self, prefill=prefill,
            )
            if logits_to_keep is None:
                self.model.base_model(input_ids, **kwargs)
                logits = None
            else:
                logits = self.model(input_ids, logits_to_keep=logits_to_keep, **kwargs).logits
        finally:
            self.model.config._attn_implementation = implementation
        # Every layer appends at the same cursor, so advance it once per forward.
        if prefill:
            self.valid_length.fill_(query_length)
        else:
            self.valid_length.add_(query_length)
        return logits

    def rewind(self, length: torch.Tensor) -> None:
        """Set the logical prefix from the scalar tensor `length`, keeping its storage."""
        self.valid_length.copy_(length)


def cached_attention(
    module: Qwen3Attention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    qwen3_cache: Qwen3Cache,
    prefill: bool,
    scaling: float,
    **kwargs: object,
) -> tuple[torch.Tensor, None]:
    """Write this layer's KV and return causal attention output without weights.

    Args:
        module: Qwen3 attention layer that identifies the cache slot.
        query: Query heads in batch, head, sequence, channel order.
        key: New keys in the same layout, with the KV head count.
        value: New values with the same shape as `key`.
        attention_mask: Unused Transformers argument. The kernel handles causality.
        qwen3_cache: Shared layer storage and pre-append cursor for this forward.
        prefill: Write a fresh prompt starting at position zero.
        scaling: Multiplier for attention scores before softmax.
        **kwargs: Unused options supplied by Transformers.
    """
    layer_idx = module.layer_idx
    layer_cache = qwen3_cache.layers[layer_idx]
    if layer_cache is None:
        # Keys are shaped (batch, KV heads, input tokens, head dim).
        # Use capacity for the token axis to reserve room for later decode steps.
        shape = (key.shape[0], key.shape[1], qwen3_cache.capacity, key.shape[-1])
        layer_cache = qwen3_cache.layers[layer_idx] = (key.new_zeros(shape), value.new_zeros(shape))
    keys, values = layer_cache
    # Keep storage head-major and pass sequence-major views to FlashAttention.
    if prefill:
        length = key.shape[2]
        keys[:, :, :length].copy_(key)
        values[:, :, :length].copy_(value)
        output = qwen3_cache.kernel.flash_attn_func(
            query.transpose(1, 2), keys[:, :, :length].transpose(1, 2),
            values[:, :, :length].transpose(1, 2), causal=True, softmax_scale=scaling,
        )
        return output, None
    pre_append_length = qwen3_cache.valid_length
    output = qwen3_cache.kernel.flash_attn_with_kvcache(
        query.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2),
        k=key.transpose(1, 2), v=value.transpose(1, 2), cache_seqlens=pre_append_length,
        causal=True, softmax_scale=scaling,
        num_splits=qwen3_cache.num_splits,
    )
    return output, None


AttentionInterface.register('qwen3_kvcache', cached_attention)
