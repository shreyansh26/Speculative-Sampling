import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from examples.speculative_sampling import speculative_sampling


class TransitionModel(torch.nn.Module):
    """Use each input token to select a row of next-token logits."""

    def __init__(self, next_tokens: list[int]) -> None:
        super().__init__()
        self.logits = torch.full((len(next_tokens), len(next_tokens)), -torch.inf)
        self.logits.scatter_(1, torch.tensor(next_tokens)[:, None], 0)
        self.calls = 0

    def forward(self, tokens: torch.Tensor, *, use_cache: bool) -> SimpleNamespace:
        assert use_cache is False
        self.calls += 1
        return SimpleNamespace(logits=self.logits[tokens])


class EducationalSamplingTests(unittest.TestCase):
    def test_rejection_and_all_accepted_bonus(self):
        prompt = torch.tensor([[3, 0]])
        expected = [[3, 0, 1, 2, 3, 0]]
        for temperature in (0, 0.5):
            for draft_transitions, target_calls in (
                ([2, 2, 3, 0], 2),  # Reject the first proposal.
                ([1, 3, 3, 0], 2),  # Reject the second proposal.
                ([1, 2, 3, 0], 1),  # Accept all three proposals and append a bonus.
            ):
                with self.subTest(temperature=temperature, draft_transitions=draft_transitions):
                    target = TransitionModel([1, 2, 3, 0])
                    draft = TransitionModel(draft_transitions)
                    output = speculative_sampling(
                        target, draft, prompt, target_len=6, lookahead=3, temperature=temperature, debug=False,
                    )
                    self.assertEqual(output.tolist(), expected)
                    self.assertEqual(target.calls, target_calls)
                    self.assertEqual(prompt.tolist(), [[3, 0]])

    def test_correction_draws_from_positive_residual(self):
        target = TransitionModel([1, 2, 0])
        target.logits[0] = torch.tensor([0.0, 0.75, 0.25]).log()
        draft = TransitionModel([1, 2, 0])
        # Proposal 1 has p=0.75 and q=1. A draw of 0.9 rejects it. Only
        # token 2 has positive residual mass, even though 1 is the target mode.
        with patch('examples.speculative_sampling.torch.rand_like', return_value=torch.tensor(0.9)):
            result = speculative_sampling(target, draft, torch.tensor([[0]]), target_len=2, debug=False)
        self.assertEqual(result.tolist(), [[0, 2]])

    def test_output_budget_clips_the_last_round(self):
        target = TransitionModel([1, 2, 3, 0])
        draft = TransitionModel([1, 2, 3, 0])
        prompt = torch.tensor([[3, 0]])
        output = speculative_sampling(target, draft, prompt, target_len=3, lookahead=4, debug=False)
        self.assertEqual(output.tolist(), [[3, 0, 1]])
        self.assertEqual((target.calls, draft.calls), (1, 1))

        output = speculative_sampling(target, draft, prompt, target_len=2, debug=False)
        self.assertEqual(output.tolist(), [[3, 0]])
        self.assertEqual((target.calls, draft.calls), (1, 1))
