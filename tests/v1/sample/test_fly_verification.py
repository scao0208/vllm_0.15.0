# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Tests for FLy (Training-Free Loosely Speculative Decoding) verification.

Tests cover:
- FLy disabled matches standard SPD behavior
- High-entropy mismatch with clean window → accept draft token
- High-entropy mismatch with dirty window → reject
- Low-entropy mismatch → reject immediately (entropy gate)
- Boundary window (window extends past K) → conservative reject
- Multiple deferred mismatches with clean windows
- FLyStats counter correctness
- Random sampling mode
"""

import math

import pytest
import torch

from vllm.v1.sample.fly_verification import (
    FLyStats,
    compute_normalized_entropy,
    fly_verify_greedy,
    fly_verify_random,
)
from vllm.v1.sample.rejection_sampler import PLACEHOLDER_TOKEN_ID

DEVICE = "cpu"
VOCAB_SIZE = 100


def _make_peaked_probs(target_id: int, vocab_size: int = VOCAB_SIZE) -> torch.Tensor:
    """Create a peaked probability distribution (low entropy).
    Puts 0.99 on target_id, rest spread uniformly."""
    probs = torch.full((vocab_size,), 0.01 / (vocab_size - 1))
    probs[target_id] = 0.99
    return probs


def _make_uniform_probs(vocab_size: int = VOCAB_SIZE) -> torch.Tensor:
    """Create a uniform probability distribution (high entropy)."""
    return torch.full((vocab_size,), 1.0 / vocab_size)


def _make_high_entropy_probs(
    target_id: int, vocab_size: int = VOCAB_SIZE
) -> torch.Tensor:
    """Create a high-entropy distribution where target_id has slightly more
    probability but many tokens are plausible."""
    # Spread probability across top 20 tokens
    probs = torch.full((vocab_size,), 0.001)
    top_k = 20
    for i in range(top_k):
        probs[i] = 1.0 / top_k
    # Renormalize
    probs = probs / probs.sum()
    return probs


def _build_greedy_inputs(
    draft_ids: list[list[int]],
    target_ids: list[list[int]],
    target_probs_list: list[list[torch.Tensor]],
    bonus_ids: list[int],
):
    """Build tensors needed for fly_verify_greedy.

    Args:
        draft_ids: per-request list of draft token IDs.
        target_ids: per-request list of target argmax IDs.
        target_probs_list: per-request list of probability vectors per position.
        bonus_ids: per-request bonus token ID.
    """
    batch_size = len(draft_ids)
    num_draft_tokens = [len(d) for d in draft_ids]
    flat_draft = sum(draft_ids, [])
    flat_target = sum(target_ids, [])
    num_tokens = len(flat_draft)

    draft_token_ids = torch.tensor(flat_draft, dtype=torch.int32, device=DEVICE)
    target_argmax = torch.tensor(flat_target, dtype=torch.int64, device=DEVICE)

    # Build target_probs matrix
    all_probs = []
    for req_probs in target_probs_list:
        all_probs.extend(req_probs)
    target_probs = torch.stack(all_probs)

    cu_num = torch.tensor(
        [sum(num_draft_tokens[: i + 1]) for i in range(batch_size)],
        dtype=torch.int32,
        device=DEVICE,
    )
    max_spec_len = max(num_draft_tokens) if num_draft_tokens else 0
    bonus_token_ids = torch.tensor(bonus_ids, dtype=torch.int32, device=DEVICE)

    output_token_ids = torch.full(
        (batch_size, max_spec_len + 1),
        PLACEHOLDER_TOKEN_ID,
        dtype=torch.int32,
        device=DEVICE,
    )

    return (
        draft_token_ids,
        num_draft_tokens,
        cu_num,
        target_probs,
        target_argmax,
        bonus_token_ids,
        max_spec_len,
        output_token_ids,
    )


class TestComputeNormalizedEntropy:
    def test_peaked_distribution(self):
        """Peaked distribution should have low entropy."""
        probs = _make_peaked_probs(5)
        h = compute_normalized_entropy(probs)
        assert h < 0.1

    def test_uniform_distribution(self):
        """Uniform distribution should have entropy close to 1."""
        probs = _make_uniform_probs()
        h = compute_normalized_entropy(probs)
        assert abs(h - 1.0) < 0.01

    def test_high_entropy_distribution(self):
        """High-entropy distribution should be above typical theta=0.3."""
        probs = _make_high_entropy_probs(5)
        h = compute_normalized_entropy(probs)
        assert h > 0.3


class TestFlyVerifyGreedy:
    def test_perfect_match_same_as_standard(self):
        """When all draft tokens match, FLy behaves identically to standard SPD."""
        draft_ids = [[1, 2, 3]]
        target_ids = [[1, 2, 3]]
        probs = [_make_peaked_probs(i) for i in [1, 2, 3]]
        bonus_ids = [99]

        inputs = _build_greedy_inputs(draft_ids, target_ids, [probs], bonus_ids)
        (
            draft_token_ids, num_draft_tokens, cu_num,
            target_probs, target_argmax, bonus_token_ids,
            max_spec_len, output_token_ids,
        ) = inputs

        stats = FLyStats()
        fly_verify_greedy(
            draft_token_ids, num_draft_tokens, cu_num,
            target_probs, target_argmax, bonus_token_ids,
            max_spec_len, theta=0.3, window_size=6,
            output_token_ids=output_token_ids, is_greedy=None, stats=stats,
        )

        # All accepted + bonus
        expected = torch.tensor(
            [[1, 2, 3, 99]], dtype=torch.int32, device=DEVICE
        )
        assert torch.equal(output_token_ids, expected)
        assert stats.num_deferred == 0

    def test_low_entropy_rejects_immediately(self):
        """Mismatch with peaked (low entropy) distribution → reject at mismatch."""
        # draft: [1, 2, 3], target argmax: [1, 5, 3]
        # At pos 1: draft=2, target=5, low entropy → reject immediately
        draft_ids = [[1, 2, 3]]
        target_ids = [[1, 5, 3]]
        probs = [
            _make_peaked_probs(1),
            _make_peaked_probs(5),  # low entropy at mismatch
            _make_peaked_probs(3),
        ]
        bonus_ids = [99]

        inputs = _build_greedy_inputs(draft_ids, target_ids, [probs], bonus_ids)
        (
            draft_token_ids, num_draft_tokens, cu_num,
            target_probs, target_argmax, bonus_token_ids,
            max_spec_len, output_token_ids,
        ) = inputs

        stats = FLyStats()
        fly_verify_greedy(
            draft_token_ids, num_draft_tokens, cu_num,
            target_probs, target_argmax, bonus_token_ids,
            max_spec_len, theta=0.3, window_size=2,
            output_token_ids=output_token_ids, is_greedy=None, stats=stats,
        )

        # Accept pos 0 (match), reject at pos 1 (write target token 5)
        expected = torch.tensor(
            [[1, 5, PLACEHOLDER_TOKEN_ID, PLACEHOLDER_TOKEN_ID]],
            dtype=torch.int32, device=DEVICE,
        )
        assert torch.equal(output_token_ids, expected)
        assert stats.num_entropy_gate_rejections == 1
        assert stats.num_deferred == 0

    def test_high_entropy_clean_window_accepts(self):
        """Mismatch at pos 1, high entropy, all W tokens after match → accept."""
        # K=8: draft: [10, 20, 30, 40, 50, 60, 70, 80]
        # target:     [10, 99, 30, 40, 50, 60, 70, 80]
        # Mismatch at pos 1: draft=20, target=99, high entropy
        # Window W=2: check pos 2,3 → both match → accept draft token 20
        W = 2
        draft_ids = [[10, 20, 30, 40, 50, 60, 70, 80]]
        target_ids = [[10, 99, 30, 40, 50, 60, 70, 80]]
        probs = [
            _make_peaked_probs(10),
            _make_uniform_probs(),   # high entropy at mismatch pos 1
            _make_peaked_probs(30),
            _make_peaked_probs(40),
            _make_peaked_probs(50),
            _make_peaked_probs(60),
            _make_peaked_probs(70),
            _make_peaked_probs(80),
        ]
        bonus_ids = [99]

        inputs = _build_greedy_inputs(draft_ids, target_ids, [probs], bonus_ids)
        (
            draft_token_ids, num_draft_tokens, cu_num,
            target_probs, target_argmax, bonus_token_ids,
            max_spec_len, output_token_ids,
        ) = inputs

        stats = FLyStats()
        fly_verify_greedy(
            draft_token_ids, num_draft_tokens, cu_num,
            target_probs, target_argmax, bonus_token_ids,
            max_spec_len, theta=0.3, window_size=W,
            output_token_ids=output_token_ids, is_greedy=None, stats=stats,
        )

        # pos 0: match (10)
        # pos 1: mismatch but deferred & accepted (keep draft 20)
        # pos 2-3: written as part of window (30, 40)
        # pos 4-7: matches (50, 60, 70, 80)
        # all accepted → bonus appended
        expected = torch.tensor(
            [[10, 20, 30, 40, 50, 60, 70, 80, 99]],
            dtype=torch.int32, device=DEVICE,
        )
        assert torch.equal(output_token_ids, expected)
        assert stats.num_deferred == 1
        assert stats.num_deferred_accepted == 1
        assert stats.num_deferred_rejected == 0

    def test_high_entropy_dirty_window_rejects(self):
        """Mismatch at pos 1, high entropy, another mismatch in window → reject."""
        # K=6: draft: [10, 20, 30, 40, 50, 60]
        # target:     [10, 99, 88, 40, 50, 60]
        # Mismatch at pos 1: high entropy, window W=3: check pos 2,3,4
        # pos 2: draft=30 != target=88 → dirty window → reject at pos 1
        W = 3
        draft_ids = [[10, 20, 30, 40, 50, 60]]
        target_ids = [[10, 99, 88, 40, 50, 60]]
        probs = [
            _make_peaked_probs(10),
            _make_uniform_probs(),  # high entropy at mismatch
            _make_peaked_probs(88),
            _make_peaked_probs(40),
            _make_peaked_probs(50),
            _make_peaked_probs(60),
        ]
        bonus_ids = [99]

        inputs = _build_greedy_inputs(draft_ids, target_ids, [probs], bonus_ids)
        (
            draft_token_ids, num_draft_tokens, cu_num,
            target_probs, target_argmax, bonus_token_ids,
            max_spec_len, output_token_ids,
        ) = inputs

        stats = FLyStats()
        fly_verify_greedy(
            draft_token_ids, num_draft_tokens, cu_num,
            target_probs, target_argmax, bonus_token_ids,
            max_spec_len, theta=0.3, window_size=W,
            output_token_ids=output_token_ids, is_greedy=None, stats=stats,
        )

        # pos 0: match (10)
        # pos 1: mismatch, high entropy, dirty window → reject (write 99)
        expected = torch.tensor(
            [[10, 99, PLACEHOLDER_TOKEN_ID, PLACEHOLDER_TOKEN_ID,
              PLACEHOLDER_TOKEN_ID, PLACEHOLDER_TOKEN_ID, PLACEHOLDER_TOKEN_ID]],
            dtype=torch.int32, device=DEVICE,
        )
        assert torch.equal(output_token_ids, expected)
        assert stats.num_deferred == 1
        assert stats.num_deferred_rejected == 1
        assert stats.num_deferred_accepted == 0

    def test_boundary_window_rejects(self):
        """Mismatch near end, window extends past K → conservative reject."""
        # K=3, W=3: mismatch at pos 1, window would need pos 2,3,4 but K=3
        draft_ids = [[10, 20, 30]]
        target_ids = [[10, 99, 30]]
        probs = [
            _make_peaked_probs(10),
            _make_uniform_probs(),  # high entropy at mismatch
            _make_peaked_probs(30),
        ]
        bonus_ids = [99]

        inputs = _build_greedy_inputs(draft_ids, target_ids, [probs], bonus_ids)
        (
            draft_token_ids, num_draft_tokens, cu_num,
            target_probs, target_argmax, bonus_token_ids,
            max_spec_len, output_token_ids,
        ) = inputs

        stats = FLyStats()
        fly_verify_greedy(
            draft_token_ids, num_draft_tokens, cu_num,
            target_probs, target_argmax, bonus_token_ids,
            max_spec_len, theta=0.3, window_size=3,
            output_token_ids=output_token_ids, is_greedy=None, stats=stats,
        )

        # pos 0: match (10)
        # pos 1: mismatch, high entropy, but pos+W=4 >= K=3 → boundary reject
        expected = torch.tensor(
            [[10, 99, PLACEHOLDER_TOKEN_ID, PLACEHOLDER_TOKEN_ID]],
            dtype=torch.int32, device=DEVICE,
        )
        assert torch.equal(output_token_ids, expected)
        assert stats.num_deferred == 1
        assert stats.num_deferred_rejected == 1

    def test_multiple_deferred_mismatches(self):
        """Two separate high-entropy mismatches, both with clean windows."""
        # K=10, W=2
        # draft:  [10, 20, 30, 40, 50, 60, 70, 80, 90, 95]
        # target: [10, 99, 30, 40, 50, 88, 70, 80, 90, 95]
        # Mismatch at pos 1: high entropy, window [2,3] match → accept
        # Mismatch at pos 5: high entropy, window [6,7] match → accept
        W = 2
        draft_ids = [[10, 20, 30, 40, 50, 60, 70, 80, 90, 95]]
        target_ids = [[10, 99, 30, 40, 50, 88, 70, 80, 90, 95]]
        probs = [
            _make_peaked_probs(10),
            _make_uniform_probs(),   # high entropy mismatch 1
            _make_peaked_probs(30),
            _make_peaked_probs(40),
            _make_peaked_probs(50),
            _make_uniform_probs(),   # high entropy mismatch 2
            _make_peaked_probs(70),
            _make_peaked_probs(80),
            _make_peaked_probs(90),
            _make_peaked_probs(95),
        ]
        bonus_ids = [77]

        inputs = _build_greedy_inputs(draft_ids, target_ids, [probs], bonus_ids)
        (
            draft_token_ids, num_draft_tokens, cu_num,
            target_probs, target_argmax, bonus_token_ids,
            max_spec_len, output_token_ids,
        ) = inputs

        stats = FLyStats()
        fly_verify_greedy(
            draft_token_ids, num_draft_tokens, cu_num,
            target_probs, target_argmax, bonus_token_ids,
            max_spec_len, theta=0.3, window_size=W,
            output_token_ids=output_token_ids, is_greedy=None, stats=stats,
        )

        # All tokens accepted (both mismatches deferred & accepted) + bonus
        expected = torch.tensor(
            [[10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 77]],
            dtype=torch.int32, device=DEVICE,
        )
        assert torch.equal(output_token_ids, expected)
        assert stats.num_deferred == 2
        assert stats.num_deferred_accepted == 2

    def test_stats_populated(self):
        """Verify FLyStats counters match expectations for a mixed scenario."""
        # K=6, W=2
        # Req 0: mismatch pos 0, low entropy → gate rejection
        # Req 1: mismatch pos 1, high entropy, clean window → deferred accept
        draft_ids_0 = [20, 30, 40, 50, 60, 70]
        target_ids_0 = [99, 30, 40, 50, 60, 70]
        probs_0 = [
            _make_peaked_probs(99),  # low entropy → gate reject
            _make_peaked_probs(30),
            _make_peaked_probs(40),
            _make_peaked_probs(50),
            _make_peaked_probs(60),
            _make_peaked_probs(70),
        ]

        draft_ids_1 = [10, 20, 30, 40, 50, 60]
        target_ids_1 = [10, 99, 30, 40, 50, 60]
        probs_1 = [
            _make_peaked_probs(10),
            _make_uniform_probs(),  # high entropy → defer
            _make_peaked_probs(30),
            _make_peaked_probs(40),
            _make_peaked_probs(50),
            _make_peaked_probs(60),
        ]

        inputs = _build_greedy_inputs(
            [draft_ids_0, draft_ids_1],
            [target_ids_0, target_ids_1],
            [probs_0, probs_1],
            [88, 77],
        )
        (
            draft_token_ids, num_draft_tokens, cu_num,
            target_probs, target_argmax, bonus_token_ids,
            max_spec_len, output_token_ids,
        ) = inputs

        stats = FLyStats()
        fly_verify_greedy(
            draft_token_ids, num_draft_tokens, cu_num,
            target_probs, target_argmax, bonus_token_ids,
            max_spec_len, theta=0.3, window_size=2,
            output_token_ids=output_token_ids, is_greedy=None, stats=stats,
        )

        assert stats.num_entropy_gate_rejections == 1  # req 0
        assert stats.num_deferred == 1  # req 1
        assert stats.num_deferred_accepted == 1  # req 1

    def test_fly_disabled_matches_standard(self):
        """With standard SPD (no FLy), mismatch at pos 1 → reject immediately
        even if entropy is high. Verify FLy produces different result."""
        # K=6, W=2
        # draft:  [10, 20, 30, 40, 50, 60]
        # target: [10, 99, 30, 40, 50, 60]
        # High entropy at pos 1

        draft_ids = [[10, 20, 30, 40, 50, 60]]
        target_ids = [[10, 99, 30, 40, 50, 60]]
        probs = [
            _make_peaked_probs(10),
            _make_uniform_probs(),
            _make_peaked_probs(30),
            _make_peaked_probs(40),
            _make_peaked_probs(50),
            _make_peaked_probs(60),
        ]
        bonus_ids = [77]

        # Standard SPD (simulate by checking argmax match only)
        inputs = _build_greedy_inputs(draft_ids, target_ids, [probs], bonus_ids)
        (
            draft_token_ids, num_draft_tokens, cu_num,
            target_probs, target_argmax, bonus_token_ids,
            max_spec_len, output_standard,
        ) = inputs

        # Run with very low theta (effectively disabling FLy acceptance)
        fly_verify_greedy(
            draft_token_ids, num_draft_tokens, cu_num,
            target_probs, target_argmax, bonus_token_ids,
            max_spec_len, theta=1.1, window_size=2,  # theta > 1 → never passes gate
            output_token_ids=output_standard, is_greedy=None,
        )

        # Should reject at pos 1 (standard behavior)
        assert output_standard[0, 0].item() == 10
        assert output_standard[0, 1].item() == 99
        assert output_standard[0, 2].item() == PLACEHOLDER_TOKEN_ID

        # Now run with FLy enabled (normal theta)
        inputs2 = _build_greedy_inputs(draft_ids, target_ids, [probs], bonus_ids)
        _, _, _, _, _, _, _, output_fly = inputs2

        fly_verify_greedy(
            draft_token_ids, num_draft_tokens, cu_num,
            target_probs, target_argmax, bonus_token_ids,
            max_spec_len, theta=0.3, window_size=2,
            output_token_ids=output_fly, is_greedy=None,
        )

        # FLy should accept the mismatch (high entropy + clean window)
        assert output_fly[0, 0].item() == 10
        assert output_fly[0, 1].item() == 20  # draft token kept
        # All remaining accepted + bonus
        assert output_fly[0, -1].item() != PLACEHOLDER_TOKEN_ID


class TestFlyVerifyRandom:
    def test_random_high_entropy_clean_window_accepts(self):
        """Random sampling: mismatch at pos 1, high entropy, clean window → accept."""
        batch_size = 1
        K = 6
        W = 2
        vocab_size = VOCAB_SIZE

        # Draft tokens and target distribution
        draft_ids = [10, 20, 30, 40, 50, 60]
        draft_token_ids = torch.tensor(draft_ids, dtype=torch.int32, device=DEVICE)

        # Create draft_probs: assign 0.5 to draft token, 0.5/(V-1) elsewhere
        draft_probs = torch.full((K, vocab_size), 0.5 / (vocab_size - 1))
        for i, d in enumerate(draft_ids):
            draft_probs[i, d] = 0.5

        # Target probs: match at all positions except pos 1
        target_probs_list = []
        for i, d in enumerate(draft_ids):
            if i == 1:
                # High entropy, low prob for draft token → will fail base test
                target_probs_list.append(_make_uniform_probs(vocab_size))
            else:
                # High prob for draft token → passes base test
                p = torch.full((vocab_size,), 0.01 / (vocab_size - 1))
                p[d] = 0.99
                target_probs_list.append(p)
        target_probs = torch.stack(target_probs_list)

        # Uniform probs: set to make pos 1 fail (high threshold)
        # For pos 1: target_prob[20] / draft_prob[20] = (1/100) / 0.5 = 0.02
        # uniform > 0.02 → reject
        uniform_probs = torch.full((K,), 0.5, dtype=torch.float64, device=DEVICE)
        # But window positions should pass
        for w in range(2, 2 + W):
            uniform_probs[w] = 0.001  # easy pass

        # Make sure other positions pass too
        uniform_probs[0] = 0.001
        for i in range(2 + W, K):
            uniform_probs[i] = 0.001

        num_draft_tokens = [K]
        cu_num = torch.tensor([K], dtype=torch.int32, device=DEVICE)
        bonus_token_ids = torch.tensor([77], dtype=torch.int32, device=DEVICE)

        # Recovered tokens (used on rejection)
        recovered_token_ids = torch.tensor(
            [99, 98, 97, 96, 95, 94], dtype=torch.int32, device=DEVICE
        )

        output_token_ids = torch.full(
            (batch_size, K + 1),
            PLACEHOLDER_TOKEN_ID,
            dtype=torch.int32,
            device=DEVICE,
        )

        stats = FLyStats()
        fly_verify_random(
            draft_token_ids, num_draft_tokens, cu_num,
            draft_probs, target_probs, bonus_token_ids,
            recovered_token_ids, uniform_probs,
            K, vocab_size, theta=0.3, window_size=W,
            output_token_ids=output_token_ids, is_greedy=None, stats=stats,
        )

        # pos 0: accepted (draft 10)
        assert output_token_ids[0, 0].item() == 10
        # pos 1: probabilistic rejection but high entropy + clean window → accept draft
        assert output_token_ids[0, 1].item() == 20
        # All accepted → bonus at end
        assert output_token_ids[0, K].item() == 77
        assert stats.num_deferred_accepted == 1

    def test_random_low_entropy_rejects(self):
        """Random sampling: probabilistic rejection + low entropy → reject."""
        batch_size = 1
        K = 4
        vocab_size = VOCAB_SIZE

        draft_ids = [10, 20, 30, 40]
        draft_token_ids = torch.tensor(draft_ids, dtype=torch.int32, device=DEVICE)

        draft_probs = torch.full((K, vocab_size), 0.5 / (vocab_size - 1))
        for i, d in enumerate(draft_ids):
            draft_probs[i, d] = 0.5

        target_probs_list = []
        for i, d in enumerate(draft_ids):
            if i == 1:
                # Low entropy, peaked on different token
                target_probs_list.append(_make_peaked_probs(99, vocab_size))
            else:
                p = torch.full((vocab_size,), 0.01 / (vocab_size - 1))
                p[d] = 0.99
                target_probs_list.append(p)
        target_probs = torch.stack(target_probs_list)

        # Uniform: pos 1 fails base test
        uniform_probs = torch.tensor(
            [0.001, 0.999, 0.001, 0.001], dtype=torch.float64, device=DEVICE
        )

        num_draft_tokens = [K]
        cu_num = torch.tensor([K], dtype=torch.int32, device=DEVICE)
        bonus_token_ids = torch.tensor([77], dtype=torch.int32, device=DEVICE)
        recovered_token_ids = torch.tensor(
            [99, 98, 97, 96], dtype=torch.int32, device=DEVICE
        )

        output_token_ids = torch.full(
            (batch_size, K + 1),
            PLACEHOLDER_TOKEN_ID,
            dtype=torch.int32,
            device=DEVICE,
        )

        stats = FLyStats()
        fly_verify_random(
            draft_token_ids, num_draft_tokens, cu_num,
            draft_probs, target_probs, bonus_token_ids,
            recovered_token_ids, uniform_probs,
            K, vocab_size, theta=0.3, window_size=2,
            output_token_ids=output_token_ids, is_greedy=None, stats=stats,
        )

        # pos 0: accepted
        assert output_token_ids[0, 0].item() == 10
        # pos 1: rejected (low entropy gate), use recovered token
        assert output_token_ids[0, 1].item() == 98
        # Rest should be placeholders
        assert output_token_ids[0, 2].item() == PLACEHOLDER_TOKEN_ID
        assert stats.num_entropy_gate_rejections == 1
