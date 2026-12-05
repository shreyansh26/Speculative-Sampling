import torch


def get_distribution(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Normalize logits over the final (vocabulary) dimension in float32.

    Args:
        logits: Scores with arbitrary leading dimensions.
        temperature: Positive softmax temperature, or zero for a one-hot argmax.
    """
    if temperature == 0:
        # One-hot on the argmax token: wherever argmax of each row - put a 1
        return torch.zeros_like(logits, dtype=torch.float32).scatter_(
            -1, logits.argmax(dim=-1, keepdim=True), 1.0
        )
    return torch.softmax(logits.float() / temperature, dim=-1)


def sample(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Return the sampled token IDs for the first batch item.

    Args:
        logits: Batched scores with vocabulary on the last dimension.
        temperature: Positive softmax temperature, or zero for greedy decoding.
    """
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)[0]
    probs = get_distribution(logits, temperature)
    return sample_probabilities(probs)[0]


def sample_probabilities(probs: torch.Tensor) -> torch.Tensor:
    """Draw one token ID per row of nonnegative weights in `probs`.

    Each row must have positive mass and can be unnormalized. The last
    dimension is the vocabulary and is retained with size one in the result.
    """
    # Exponential races sample unnormalized weights without a CPU-GPU validation sync.
    noise = torch.empty_like(probs).exponential_()
    return (probs / noise).argmax(dim=-1, keepdim=True)
