# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Two-pass fused Triton sampler kernel for RES.

Computes fp32 entropy, argmax, optional Gumbel-max categorical draw (on the
same Philox stream as ``res_categorical``), and bf16 self-conditioning
probabilities while reading the [rows, vocab] logits tensor from HBM only twice:
  1. Streaming vocab tiles: fp32 max/sum-exp/centered entropy stats, bf16
     max/sum-exp for self-conditioning, argmax, and Philox Gumbel-max draw.
  2. Per-row combine across tiles.
  3. Second logits read writing normalized self-conditioning probabilities.
"""

import torch

from vllm.triton_utils import tl, triton

TILE = 4096


@triton.jit
def _stats_tiles(
    Logits,
    Temperature,
    Seeds,
    Offsets,
    Slots,
    Partials,
    B: tl.constexpr,
    V: tl.constexpr,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
    SAMPLE: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    inside = col < V
    x = tl.load(Logits + row.to(tl.int64) * V + col, inside, other=-float("inf")).to(
        tl.float32
    )
    x = x / tl.load(Temperature + row)
    xb = x.to(tl.bfloat16).to(tl.float32)
    m = tl.max(x, 0)
    e = tl.where(inside, tl.exp(x - m), 0.0)
    s = tl.sum(e, 0)
    c = tl.sum(e * tl.where(inside, x - m, 0.0), 0)
    mb = tl.max(xb, 0)
    sb = tl.sum(tl.where(inside, tl.exp(xb - mb), 0.0), 0)
    arg = tl.min(tl.where((x == m) & inside, col, 2147483647), 0)
    gmax = m
    gidx = arg
    if SAMPLE:
        slot = tl.load(Slots + row // B)
        seed = tl.load(Seeds + slot).to(tl.uint64) ^ 0x9E3779B97F4A7C15
        offset = tl.load(Offsets + slot).to(tl.uint64)
        index = (row % B).to(tl.uint64) * V + col.to(tl.uint64)
        bits, _, _, _ = tl.random.philox(
            seed,
            index.to(tl.uint32),
            (index >> 32).to(tl.uint32),
            offset.to(tl.uint32),
            (offset >> 32).to(tl.uint32),
        )
        u = tl.minimum(
            (bits.to(tl.float32) + 0.5) * 2.3283064365386963e-10, 0.9999999403953552
        )
        score = x - tl.log(-tl.log(u))
        gmax = tl.max(score, 0)
        gidx = tl.min(tl.where((score == gmax) & inside, col, 2147483647), 0)
    base = Partials + (row.to(tl.int64) * TILES + tile) * 8
    tl.store(base + 0, m)
    tl.store(base + 1, s)
    tl.store(base + 2, c)
    tl.store(base + 3, mb)
    tl.store(base + 4, sb)
    tl.store(base + 5, arg.to(tl.float32))
    tl.store(base + 6, gmax)
    tl.store(base + 7, gidx.to(tl.float32))


@triton.jit
def _combine(
    Partials,
    Entropy,
    Argmax,
    Sample,
    LseB,
    TILES: tl.constexpr,
    TPOW: tl.constexpr,
):
    row = tl.program_id(0)
    t = tl.arange(0, TPOW)
    ok = t < TILES
    base = Partials + (row.to(tl.int64) * TILES + t) * 8
    m = tl.load(base + 0, ok, other=-float("inf"))
    s = tl.load(base + 1, ok, other=0.0)
    c = tl.load(base + 2, ok, other=0.0)
    mb = tl.load(base + 3, ok, other=-float("inf"))
    sb = tl.load(base + 4, ok, other=0.0)
    arg = tl.load(base + 5, ok, other=0.0)
    g = tl.load(base + 6, ok, other=-float("inf"))
    gi = tl.load(base + 7, ok, other=0.0)
    m_max = tl.max(m, 0)
    w = tl.where(ok, tl.exp(m - m_max), 0.0)
    s_sum = tl.sum(s * w, 0)
    c_sum = tl.sum(w * (c + tl.where(ok, m - m_max, 0.0) * s), 0) / s_sum
    tl.store(Entropy + row, tl.log(s_sum) - c_sum)
    best = tl.min(tl.where((m == m_max) & ok, arg, 3.0e9), 0)
    tl.store(Argmax + row, best.to(tl.int64))
    g_max = tl.max(g, 0)
    tl.store(
        Sample + row, tl.min(tl.where((g == g_max) & ok, gi, 3.0e9), 0).to(tl.int64)
    )
    mb_max = tl.max(mb, 0)
    sb_sum = tl.sum(sb * tl.where(ok, tl.exp(mb - mb_max), 0.0), 0)
    tl.store(LseB + row, mb_max + tl.log(sb_sum))


@triton.jit
def _write_probs(
    Logits,
    Temperature,
    LseB,
    Probs,
    V: tl.constexpr,
    VS: tl.constexpr,
    START: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    inside = col < VS
    x = tl.load(Logits + row.to(tl.int64) * V + START + col, inside, other=0.0).to(
        tl.float32
    )
    xb = (x / tl.load(Temperature + row)).to(tl.bfloat16).to(tl.float32)
    p = tl.exp(xb - tl.load(LseB + row))
    tl.store(Probs + row.to(tl.int64) * VS + col, p.to(Probs.dtype.element_ty), inside)


def res_sample_fused(
    logits,
    temperature,
    seeds,
    offsets,
    slots,
    b,
    partials,
    *,
    sample,
    conditioning_dtype,
    vocab_start,
    vocab_end,
):
    """Return entropy, argmax, predicted (Gumbel draw if sample), and local_probs."""
    rows, v = logits.shape
    tiles = triton.cdiv(v, TILE)
    if partials.shape[0] < rows or partials.shape[1] != tiles * 8:
        raise ValueError("Partials buffer shape mismatch for res_sample_fused")
    entropy = torch.empty(rows, device=logits.device, dtype=torch.float32)
    argmax = torch.empty(rows, device=logits.device, dtype=torch.int64)
    drawn = torch.empty_like(argmax)
    lse_b = torch.empty_like(entropy)
    _stats_tiles[(rows, tiles)](
        logits,
        temperature,
        seeds,
        offsets,
        slots,
        partials,
        b,
        v,
        tiles,
        TILE,
        sample,
        num_warps=8,
    )
    _combine[(rows,)](
        partials, entropy, argmax, drawn, lse_b, tiles, triton.next_power_of_2(tiles)
    )
    vs = vocab_end - vocab_start
    probs = torch.empty(rows, vs, device=logits.device, dtype=conditioning_dtype)
    _write_probs[(rows, triton.cdiv(vs, TILE))](
        logits, temperature, lse_b, probs, v, vs, vocab_start, TILE, num_warps=8
    )
    return entropy, argmax, drawn if sample else argmax, probs
