# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eager RES transition, independent of engine scheduling.

Inputs contain exactly B queries. The first m queries encode the prefix selected
on the previous iteration. Routing acts on the B-m suffix, then refills m slots.
The caller emits the old prefix and advances computed length by precisely m.
"""

from dataclasses import dataclass

import torch


@dataclass
class RESStep:
    tokens: torch.Tensor
    accepted: torch.Tensor
    conditioning_probs: torch.Tensor
    conditioning_valid: torch.Tensor
    encode_prefix_len: torch.Tensor
    step: int
    emitted: torch.Tensor


def res_step(
    tokens: torch.Tensor,
    logits: torch.Tensor,
    accepted: torch.Tensor,
    encode_prefix_len: int,
    step: int,
    *,
    min_shift: int,
    gamma: float,
    max_steps: int,
    t_min: float,
    t_max: float,
    frozen: bool,
    temperature_schedule: str = "position",
    commit_argmax: bool = False,
    greedy: bool = True,
    renoise: bool = True,
    generator: torch.Generator | None = None,
    remaining_budget: int | None = None,
    stop_token_ids: tuple[int, ...] = (),
    conditioning_dtype: torch.dtype = torch.float32,
) -> RESStep:
    """Route the suffix; acceptance is persistent only in the frozen variant."""
    b, vocab = logits.shape
    m = encode_prefix_len
    if not 0 <= m <= b or not 1 <= min_shift <= b:
        raise ValueError("Invalid RES prefix or minimum shift")
    emitted = tokens[:m].clone()
    current = tokens[m:]
    old_accepted = accepted[m:]
    step = 0 if m else step
    valid = torch.zeros(b, dtype=torch.bool, device=tokens.device)
    pending = torch.zeros((), dtype=torch.int32, device=tokens.device)
    if m == b:
        return RESStep(
            torch.randint(
                vocab,
                (b,),
                device=tokens.device,
                dtype=tokens.dtype,
                generator=generator,
            ),
            torch.zeros_like(accepted),
            logits.new_zeros((1, 1), dtype=torch.float32).expand(b, vocab),
            valid,
            pending,
            0,
            emitted,
        )

    if temperature_schedule == "position":
        temperature = torch.linspace(t_min, t_max, b, device=logits.device)[m:]
        scaled = logits[m:].float() / temperature[:, None]
    elif temperature_schedule == "temporal":
        remaining = torch.tensor(
            max_steps - step, device=logits.device, dtype=torch.int32
        )
        temperature = t_min + (t_max - t_min) * (remaining / max_steps)
        scaled = logits[m:].float() / temperature
    else:
        raise ValueError("Unknown RES temperature schedule")
    predicted = (
        scaled.argmax(-1)
        if greedy
        else torch.multinomial(scaled.softmax(-1), 1, generator=generator).squeeze(-1)
    )
    # Match the reference's RNG consumption, including accepted positions.
    noise = torch.randint(
        vocab,
        current.shape,
        device=tokens.device,
        dtype=tokens.dtype,
        generator=generator,
    )
    entropy = torch.distributions.Categorical(logits=scaled).entropy()
    unresolved = ~old_accepted if frozen else torch.ones_like(old_accepted)
    sorted_h, indices = torch.sort(entropy[unresolved], stable=True)
    chosen = sorted_h.cumsum(0) - sorted_h <= gamma
    selected = torch.zeros_like(chosen).scatter_(0, indices, chosen)
    newly = torch.zeros_like(old_accepted)
    newly[unresolved] = selected
    if step + 1 >= max_steps:
        newly = unresolved
    ready = old_accepted | newly if frozen else newly
    routed = torch.where(
        newly,
        predicted,
        torch.where(
            old_accepted if frozen else torch.zeros_like(old_accepted),
            current,
            noise if renoise else current,
        ),
    )
    contiguous = ready.long().cumprod(0).sum()
    pending = torch.where(
        (contiguous >= min_shift) | (contiguous == current.numel()),
        contiguous,
        0,
    ).to(torch.int32)
    if remaining_budget is not None:
        pending = pending.clamp(max=remaining_budget)
    positions = torch.arange(current.numel(), device=tokens.device)
    if commit_argmax:
        routed = torch.where(positions < pending, scaled.argmax(-1), routed)
    for stop_id in stop_token_ids:
        first_stop = torch.where(
            (routed == stop_id) & (positions < pending), positions + 1, pending
        ).min()
        pending = torch.minimum(pending, first_stop.to(pending.dtype))
    # The HF adapter casts saved logits to the embedding dtype before softmax.
    probs = logits.new_zeros((b, vocab), dtype=torch.float32)
    probs[: b - m] = scaled.to(conditioning_dtype).softmax(-1, dtype=torch.float32)
    valid[: b - m] = True
    refill = torch.randint(
        vocab, (m,), device=tokens.device, dtype=tokens.dtype, generator=generator
    )
    return RESStep(
        torch.cat((routed, refill)),
        torch.cat(
            (ready if frozen else torch.zeros_like(ready), accepted.new_zeros(m))
        ),
        probs,
        valid,
        pending,
        step + 1,
        emitted,
    )
