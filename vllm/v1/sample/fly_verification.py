# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
FLy: Training-Free Loosely Speculative Decoding verification.

Reference: arXiv:2511.22972

Standard speculative decoding rejects a draft token at the first mismatch.
FLy relaxes this with a two-tier mechanism:

1. Entropy-Level Gate: At a mismatch position, if the target model's
   normalized entropy >= theta, the target is uncertain and multiple tokens
   are plausible — defer to tier 2. Otherwise reject immediately.

2. Token-Level Deferred Window: Monitor the next W tokens after the
   mismatch. If all match, the draft was semantically valid — accept it.
   If another mismatch appears, the target is self-correcting — reject.

Performance note: All GPU tensor data is transferred to CPU in a single
batch before the sequential FLy logic runs. Entropy computation is
vectorized on GPU. This avoids per-token GPU-CPU synchronization that
would otherwise dominate runtime.
"""

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.v1.sample.rejection_sampler import PLACEHOLDER_TOKEN_ID

logger = init_logger(__name__)

EPSILON = 1e-10
# Log FLy diagnostic stats every N calls
_FLY_LOG_INTERVAL = 100


@dataclass
class FLyStats:
    """Counters for FLy verification diagnostics."""

    num_deferred: int = 0
    num_deferred_accepted: int = 0
    num_deferred_rejected: int = 0
    num_entropy_gate_rejections: int = 0

    # Diagnostic: entropy at mismatch positions
    num_mismatches: int = 0
    entropy_sum: float = 0.0
    entropy_below_theta: int = 0
    entropy_above_theta: int = 0
    _call_count: int = 0
    _debug_count: int = 0
    _debug_max: int = 200

    def record_mismatch(self, entropy: float, theta: float):
        """Record entropy value at a mismatch position."""
        self.num_mismatches += 1
        self.entropy_sum += entropy
        if entropy < theta:
            self.entropy_below_theta += 1
        else:
            self.entropy_above_theta += 1

    def log_mismatch_debug(self, pos: int, draft_id: int, target_id: int,
                           h: float, target_probs_row: torch.Tensor):
        """Log detailed probability distribution at mismatch positions.
        Logs the first _debug_max mismatches to verify entropy computation."""
        if self._debug_count >= self._debug_max:
            return
        self._debug_count += 1
        probs_cpu = target_probs_row.cpu().float()
        vocab_size = probs_cpu.shape[0]
        top_vals, top_ids = probs_cpu.topk(10)
        # Manual entropy recomputation for verification
        p = probs_cpu.clamp(min=EPSILON)
        raw_entropy = -(p * p.log()).sum().item()
        max_ent = math.log(vocab_size)
        manual_h = raw_entropy / max_ent if max_ent > 0 else 0.0
        effective_tokens = math.exp(raw_entropy) if raw_entropy > 0 else 1.0
        top_str = ", ".join(
            f"id={int(top_ids[i])}:{top_vals[i]:.6f}"
            for i in range(10)
        )
        logger.info(
            "FLy DEBUG mismatch at pos=%d: draft_id=%d, target_id=%d, "
            "vectorized_h=%.6f, manual_h=%.6f, "
            "raw_entropy=%.4f nats, max_entropy=%.4f, "
            "vocab_size=%d, effective_tokens=%.1f, "
            "top10=[%s], "
            "sum(probs)=%.6f",
            pos, draft_id, target_id,
            h, manual_h,
            raw_entropy, max_ent,
            vocab_size, effective_tokens,
            top_str,
            probs_cpu.sum().item(),
        )

    def maybe_log(self):
        """Periodically log diagnostic stats."""
        self._call_count += 1
        if self._call_count % _FLY_LOG_INTERVAL != 0:
            return
        if self.num_mismatches == 0:
            logger.info("FLy stats [%d calls]: no mismatches seen",
                        self._call_count)
            return
        avg_h = self.entropy_sum / self.num_mismatches
        gate_pass_rate = self.entropy_above_theta / self.num_mismatches * 100
        logger.info(
            "FLy stats [%d calls]: mismatches=%d, "
            "avg_entropy=%.4f, gate_pass_rate=%.1f%% "
            "(below_theta=%d, above_theta=%d), "
            "deferred=%d (accepted=%d, rejected=%d), "
            "gate_rejections=%d",
            self._call_count,
            self.num_mismatches,
            avg_h,
            gate_pass_rate,
            self.entropy_below_theta,
            self.entropy_above_theta,
            self.num_deferred,
            self.num_deferred_accepted,
            self.num_deferred_rejected,
            self.num_entropy_gate_rejections,
        )


def compute_normalized_entropy(target_probs: torch.Tensor) -> float:
    """Compute normalized entropy h = -sum(p * log(p)) / log(V).

    Args:
        target_probs: 1-D probability vector of shape [vocab_size].

    Returns:
        Normalized entropy in [0, 1]. 0 means peaked (confident),
        1 means uniform (maximally uncertain).
    """
    vocab_size = target_probs.shape[0]
    max_entropy = math.log(vocab_size)
    if max_entropy == 0:
        return 0.0
    p = target_probs.clamp(min=EPSILON)
    entropy = -(p * p.log()).sum()
    return (entropy / max_entropy).item()


def compute_normalized_entropies(target_probs: torch.Tensor) -> torch.Tensor:
    """Vectorized entropy computation for all positions at once.

    Args:
        target_probs: [num_tokens, vocab_size] probability tensor.

    Returns:
        [num_tokens] tensor of normalized entropies in [0, 1].
    """
    vocab_size = target_probs.shape[-1]
    max_entropy = math.log(vocab_size)
    if max_entropy == 0:
        return torch.zeros(target_probs.shape[0],
                           device=target_probs.device,
                           dtype=target_probs.dtype)
    p = target_probs.clamp(min=EPSILON)
    entropies = -(p * p.log()).sum(dim=-1)
    return entropies / max_entropy


def fly_verify_greedy(
    draft_token_ids: torch.Tensor,
    num_draft_tokens: list[int],
    cu_num_draft_tokens: torch.Tensor,
    target_probs: torch.Tensor,
    target_argmax: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    max_spec_len: int,
    theta: float,
    window_size: int,
    output_token_ids: torch.Tensor,
    is_greedy: torch.Tensor | None,
    stats: FLyStats | None = None,
) -> None:
    """FLy verification for greedy requests. Modifies output_token_ids in-place.

    For each request, walks through draft tokens sequentially:
    - If draft matches target argmax: accept, continue.
    - On mismatch: check normalized entropy of target at that position.
      - If entropy < theta: reject (write target token), stop.
      - If entropy >= theta: defer — check next W tokens.
        - If all W match: accept the mismatch (keep draft token), skip window.
        - If any mismatch in window or window extends past K: reject, stop.
    - If all tokens accepted: append bonus token.

    Performance: computes all entropies in one vectorized GPU op, then
    transfers everything to CPU for the sequential logic. Only 2 syncs.
    """
    batch_size = len(num_draft_tokens)

    # Pre-compute all entropies in a single vectorized GPU operation.
    all_entropies = compute_normalized_entropies(target_probs)

    # Transfer ALL needed tensors to CPU in one batch (minimal sync).
    draft_ids_np = draft_token_ids.cpu().numpy()
    argmax_np = target_argmax.cpu().numpy()
    entropies_np = all_entropies.cpu().numpy()
    cu_np = cu_num_draft_tokens.cpu().numpy()
    bonus_np = bonus_token_ids.reshape(-1).cpu().numpy()
    is_greedy_np = (None if is_greedy is None
                    else is_greedy.cpu().numpy())

    # Build output on CPU (start with PLACEHOLDER).
    output_np = np.full(
        (batch_size, max_spec_len + 1),
        PLACEHOLDER_TOKEN_ID,
        dtype=np.int32,
    )

    # Sequential FLy logic on CPU (pure Python/numpy, no GPU sync).
    for req_idx in range(batch_size):
        if is_greedy_np is not None and not is_greedy_np[req_idx]:
            continue

        start = 0 if req_idx == 0 else int(cu_np[req_idx - 1])
        k = int(cu_np[req_idx]) - start

        pos = 0
        rejected = False
        while pos < k:
            draft_id = int(draft_ids_np[start + pos])
            target_id = int(argmax_np[start + pos])

            if draft_id == target_id:
                # Match — accept
                output_np[req_idx, pos] = target_id
                pos += 1
                continue

            # Mismatch at pos
            h = float(entropies_np[start + pos])
            if stats is not None:
                stats.record_mismatch(h, theta)
                if stats._debug_count < stats._debug_max:
                    stats.log_mismatch_debug(
                        pos, draft_id, target_id, h,
                        target_probs[start + pos])

            if h < theta:
                # Low entropy — target is confident, reject immediately
                output_np[req_idx, pos] = target_id
                rejected = True
                if stats is not None:
                    stats.num_entropy_gate_rejections += 1
                break

            # High entropy — defer to window check
            if stats is not None:
                stats.num_deferred += 1

            # Check if window fits
            if pos + window_size >= k:
                # Window extends past K, reject conservatively
                output_np[req_idx, pos] = target_id
                rejected = True
                if stats is not None:
                    stats.num_deferred_rejected += 1
                break

            # Check all tokens in window [pos+1 .. pos+window_size]
            window_clean = True
            for w in range(1, window_size + 1):
                if (int(draft_ids_np[start + pos + w])
                        != int(argmax_np[start + pos + w])):
                    window_clean = False
                    break

            if window_clean:
                # Accept the mismatched draft token (keep draft token)
                output_np[req_idx, pos] = draft_id
                # Also write the window tokens (they all match)
                for w in range(1, window_size + 1):
                    output_np[req_idx, pos + w] = int(
                        argmax_np[start + pos + w])
                pos += window_size + 1
                if stats is not None:
                    stats.num_deferred_accepted += 1
            else:
                # Window has mismatch — reject
                output_np[req_idx, pos] = target_id
                rejected = True
                if stats is not None:
                    stats.num_deferred_rejected += 1
                break

        if not rejected:
            # All tokens accepted — append bonus token
            output_np[req_idx, pos] = int(bonus_np[req_idx])

    # Log diagnostic stats periodically.
    if stats is not None:
        stats.maybe_log()

    # Write results back to GPU in one operation.
    output_token_ids.copy_(
        torch.from_numpy(output_np).to(output_token_ids.device))


def fly_verify_random(
    draft_token_ids: torch.Tensor,
    num_draft_tokens: list[int],
    cu_num_draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor | None,
    target_probs: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    recovered_token_ids: torch.Tensor,
    uniform_probs: torch.Tensor,
    max_spec_len: int,
    vocab_size: int,
    theta: float,
    window_size: int,
    output_token_ids: torch.Tensor,
    is_greedy: torch.Tensor | None,
    stats: FLyStats | None = None,
) -> None:
    """FLy verification for random sampling requests.

    Similar to greedy but uses the standard probabilistic acceptance test
    (target_prob / draft_prob >= uniform) as the base match criterion.

    Performance: pre-computes acceptance ratios and entropies vectorized
    on GPU, then transfers everything to CPU for sequential logic.
    """
    batch_size = len(num_draft_tokens)
    num_tokens = draft_token_ids.shape[0]
    device = target_probs.device

    # Pre-compute all entropies vectorized on GPU.
    all_entropies = compute_normalized_entropies(target_probs)

    # Pre-compute acceptance ratio components vectorized on GPU.
    # Gather target prob at each draft token: target_probs[i, draft_id[i]]
    arange_idx = torch.arange(num_tokens, device=device)
    target_at_draft = target_probs[arange_idx, draft_token_ids.long()]
    if draft_probs is not None:
        draft_at_draft = draft_probs[arange_idx, draft_token_ids.long()]
    else:
        draft_at_draft = None

    # Transfer everything to CPU in one batch.
    draft_ids_np = draft_token_ids.cpu().numpy()
    entropies_np = all_entropies.cpu().numpy()
    cu_np = cu_num_draft_tokens.cpu().numpy()
    bonus_np = bonus_token_ids.reshape(-1).cpu().numpy()
    recovered_np = recovered_token_ids.cpu().numpy()
    uniform_np = uniform_probs.cpu().numpy()
    target_at_draft_np = target_at_draft.cpu().numpy()
    draft_at_draft_np = (draft_at_draft.cpu().numpy()
                         if draft_at_draft is not None else None)
    is_greedy_np = (None if is_greedy is None
                    else is_greedy.cpu().numpy())

    # Read current output (may have greedy results from prior pass).
    output_np = output_token_ids.cpu().numpy()

    for req_idx in range(batch_size):
        # Skip greedy requests
        if is_greedy_np is not None and is_greedy_np[req_idx]:
            continue

        start = 0 if req_idx == 0 else int(cu_np[req_idx - 1])
        k = int(cu_np[req_idx]) - start

        pos = 0
        rejected = False
        while pos < k:
            idx = start + pos
            draft_id = int(draft_ids_np[idx])

            if draft_at_draft_np is not None:
                d_prob = float(draft_at_draft_np[idx])
            else:
                d_prob = 1.0

            t_prob = float(target_at_draft_np[idx])
            u = float(uniform_np[idx])

            # Standard probabilistic acceptance test
            accepted = d_prob > 0 and (t_prob / d_prob) >= u

            if accepted:
                output_np[req_idx, pos] = draft_id
                pos += 1
                continue

            # Probabilistic rejection at pos — apply FLy
            h = float(entropies_np[idx])
            if stats is not None:
                stats.record_mismatch(h, theta)

            if h < theta:
                # Low entropy — reject, use recovered token
                output_np[req_idx, pos] = int(recovered_np[idx])
                rejected = True
                if stats is not None:
                    stats.num_entropy_gate_rejections += 1
                break

            # High entropy — defer to window check
            if stats is not None:
                stats.num_deferred += 1

            if pos + window_size >= k:
                output_np[req_idx, pos] = int(recovered_np[idx])
                rejected = True
                if stats is not None:
                    stats.num_deferred_rejected += 1
                break

            # Check window using pre-computed acceptance ratios
            window_clean = True
            for w in range(1, window_size + 1):
                w_idx = start + pos + w
                if draft_at_draft_np is not None:
                    w_d_prob = float(draft_at_draft_np[w_idx])
                else:
                    w_d_prob = 1.0
                w_t_prob = float(target_at_draft_np[w_idx])
                w_u = float(uniform_np[w_idx])
                if not (w_d_prob > 0 and (w_t_prob / w_d_prob) >= w_u):
                    window_clean = False
                    break

            if window_clean:
                # Accept the mismatched draft token
                output_np[req_idx, pos] = draft_id
                for w in range(1, window_size + 1):
                    output_np[req_idx, pos + w] = int(
                        draft_ids_np[start + pos + w])
                pos += window_size + 1
                if stats is not None:
                    stats.num_deferred_accepted += 1
            else:
                output_np[req_idx, pos] = int(recovered_np[idx])
                rejected = True
                if stats is not None:
                    stats.num_deferred_rejected += 1
                break

        if not rejected:
            output_np[req_idx, pos] = int(bonus_np[req_idx])

    # Log diagnostic stats periodically.
    if stats is not None:
        stats.maybe_log()

    # Write results back to GPU.
    output_token_ids.copy_(
        torch.from_numpy(output_np).to(output_token_ids.device))
