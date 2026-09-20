# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Batched rolling EB math; the eager transition remains the oracle.

Random tokens are supplied by the caller to preserve each request's exact
PyTorch generator consumption. No data-dependent host reads occur here.
"""

import torch


def rolling_statistics(
    logits, temperature, *, conditioning_dtype, vocab_start, vocab_end
):
    scaled = logits.float() / temperature[:, None]
    # The eager entry point retains reduction/cast arithmetic. The optional
    # fused entry point below can change full-checkpoint trajectories. This is the exact
    # Categorical operation sequence, without argument validation's
    # device-to-host synchronization. Retain normalization before softmax.
    normalized = scaled - scaled.logsumexp(-1, keepdim=True)
    entropy = -(
        normalized.clamp(min=torch.finfo(normalized.dtype).min) * normalized.softmax(-1)
    ).sum(-1)
    predicted = scaled.argmax(-1)
    # Only materialize this TP rank's probability shard, already in GEMM dtype.
    probabilities = scaled.to(conditioning_dtype).softmax(-1, dtype=torch.float32)
    local_probs = probabilities[:, vocab_start:vocab_end].to(conditioning_dtype)
    return entropy, predicted, local_probs


rolling_statistics_fused = torch.compile(
    rolling_statistics,
    fullgraph=True,
    dynamic=False,
    options={"emulate_precision_casts": True},
)


@torch.compile(fullgraph=True, dynamic=False)
def rolling_route(
    tokens,
    accepted,
    entropy,
    predicted,
    noise_and_refill,
    m,
    steps,
    budgets,
    stops,
    *,
    min_shift,
    gamma,
    max_steps,
    frozen,
    renoise,
    stop_flags=None,
    commit_argmax=False,
    argmax_tokens=None,
):
    n, b = tokens.shape
    positions = torch.arange(b, device=tokens.device)[None, :]
    suffix = positions >= m[:, None]
    eligible = suffix & (~accepted if frozen else torch.ones_like(accepted))
    effective_steps = torch.where(m > 0, 0, steps)
    ranked, indices = torch.sort(
        torch.where(eligible, entropy, float("inf")), stable=True, dim=-1
    )
    chosen = ranked.cumsum(-1) - ranked <= gamma
    selected = torch.zeros_like(chosen).scatter(1, indices, chosen) & eligible
    selected = selected | ((effective_steps[:, None] + 1 >= max_steps) & eligible)
    ready = (accepted | selected) & suffix if frozen else selected
    contiguous = torch.where(suffix & ~ready, positions, b).amin(-1) - m
    pending = torch.where(
        (contiguous >= min_shift) | (contiguous == b - m), contiguous, 0
    ).to(torch.int32)
    pending = torch.minimum(pending, budgets)
    gather = (positions + m[:, None]).clamp(max=b - 1).expand(n, b)
    current = tokens.gather(1, gather)
    new = predicted.gather(1, gather)
    take = selected.gather(1, gather)
    stay = accepted.gather(1, gather) if frozen else torch.zeros_like(take)
    routed = torch.where(
        take, new, torch.where(stay | (not renoise), current, noise_and_refill)
    )
    valid = positions < b - m[:, None]
    routed = torch.where(valid, routed, noise_and_refill)
    next_accepted = (
        ready.gather(1, gather) & valid if frozen else torch.zeros_like(accepted)
    )
    if commit_argmax:
        routed = torch.where(
            positions < pending[:, None], argmax_tokens.gather(1, gather), routed
        )
    is_stop = (
        stop_flags.gather(1, routed)
        if stop_flags is not None
        else (routed[:, :, None] == stops[:, None, :]).any(-1)
    )
    pending = torch.minimum(
        pending,
        torch.where(is_stop & (positions < pending[:, None]), positions + 1, b).amin(
            -1
        ),
    ).to(torch.int32)
    next_steps = torch.where(m == b, 0, effective_steps + 1)
    return routed, next_accepted, valid, pending, next_steps, gather
