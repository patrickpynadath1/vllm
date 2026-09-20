# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent GPU rolling state and graph-capturable Philox draws."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _sample_tiles(
    Logits,
    Temperature,
    Seeds,
    Offsets,
    Slots,
    Scores,
    Choices,
    B: tl.constexpr,
    V: tl.constexpr,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    slot = tl.load(Slots + row // B)
    # Separate the categorical stream from uniform refill draws. Absolute
    # vocabulary coordinates make draws independent of tile/batch layout.
    seed = tl.load(Seeds + slot).to(tl.uint64) ^ 0x9E3779B97F4A7C15
    offset = tl.load(Offsets + slot).to(tl.uint64)
    col = tile * BLOCK + tl.arange(0, BLOCK)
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
    value = tl.load(Logits + row * V + col, col < V, other=-float("inf")).to(tl.float32)
    temperature = tl.load(Temperature + row)
    score = value / temperature - tl.log(-tl.log(u))
    maximum = tl.max(score, 0)
    winner = tl.min(tl.where((score == maximum) & (col < V), col, 2147483647), 0)
    tl.store(Scores + row * TILES + tile, maximum)
    tl.store(Choices + row * TILES + tile, winner)


def rolling_categorical(logits, temperature, seeds, offsets, slots, b, scores, choices):
    """Gumbel-max categorical draws without a full-vocabulary noise buffer.

    Distribution matches softmax(logits / temperature); the RNG stream is
    intentionally independent of PyTorch multinomial's implementation.
    """
    v = logits.shape[-1]
    _sample_tiles[(logits.shape[0], scores.shape[1])](
        logits,
        temperature,
        seeds,
        offsets,
        slots,
        scores,
        choices,
        b,
        v,
        scores.shape[1],
        4096,
    )
    return choices.gather(1, scores.argmax(-1, keepdim=True)).squeeze(-1)


@triton.jit
def _rolling_noise(
    Seeds,
    Offsets,
    Slots,
    M,
    Noise,
    NextOffsets,
    B: tl.constexpr,
    V: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    pos = tl.arange(0, BLOCK)
    slot = tl.load(Slots + row)
    seed = tl.load(Seeds + slot).to(tl.uint64)
    offset = tl.load(Offsets + slot).to(tl.uint64)
    m = tl.load(M + row)
    suffix = B - m
    refill = pos >= suffix
    # For <=256 int64 randint elements, PyTorch gives one curand subsequence
    # to each output element, uses curand4.x, and reserves four offsets per
    # nonempty call. Match its two calls: noise[B-m], then refill[m].
    sequence = tl.where(refill, pos - suffix, pos).to(tl.uint32)
    draw_offset = offset + tl.where(refill & (suffix > 0), 4, 0)
    counter = draw_offset // 4
    value, _, _, _ = tl.random.philox(
        seed,
        counter.to(tl.uint32),
        (counter >> 32).to(tl.uint32),
        sequence,
        tl.full((BLOCK,), 0, tl.uint32),
    )
    tl.store(Noise + row * B + pos, (value % V).to(tl.int64), pos < B)
    tl.store(
        NextOffsets + row,
        offset + 4 * ((suffix > 0).to(tl.int32) + (m > 0).to(tl.int32)),
    )


def rolling_noise(seeds, offsets, slots, m, noise, next_offsets, vocab):
    b = noise.shape[1]
    if not 1 <= b <= 256 or not 0 < vocab < 2**28:
        raise ValueError("Exact GPU randint currently requires B<=256 and vocab<2**28")
    _rolling_noise[(len(slots),)](
        seeds,
        offsets,
        slots,
        m,
        noise,
        next_offsets,
        b,
        vocab,
        triton.next_power_of_2(b),
    )


@triton.jit
def _finish(
    Slots,
    Decode,
    Old,
    Tokens,
    Accepted,
    M,
    Pending,
    Steps,
    Budgets,
    Offsets,
    Soft,
    Normalizer,
    Canvas,
    StateAccepted,
    StateM,
    StateSteps,
    StateValid,
    StateSoft,
    StateBudgets,
    StateOffsets,
    Draft,
    Sampled,
    NumSampled,
    B: tl.constexpr,
    H: tl.constexpr,
    DRAFT_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    TOKEN_BLOCK: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    slot = tl.load(Slots + row)
    m = tl.load(M + row)
    x = tile * BLOCK + tl.arange(0, BLOCK)
    q, h = x // H, x % H
    valid = q < B - m
    soft = tl.load(Soft + (row * B + q + m) * H + h, (x < B * H) & valid, other=0).to(
        tl.float32
    )
    scale = tl.load(Normalizer).to(tl.float32)
    # Eager multiplies BF16 soft embeddings and rounds before float32 storage.
    soft = (soft * scale).to(Soft.dtype.element_ty)
    tl.store(StateSoft + (slot * B) * H + x, soft, x < B * H)
    if tile == 0:
        pos = tl.arange(0, TOKEN_BLOCK)
        token = tl.load(Tokens + row * B + pos, pos < B, other=0)
        old = tl.load(Old + row * B + pos, pos < B, other=0)
        accepted = tl.load(Accepted + row * B + pos, pos < B, other=0)
        decode = tl.load(Decode + row)
        tl.store(Canvas + slot * B + pos, token, pos < B)
        tl.store(Draft + slot * DRAFT_STRIDE + pos, token, pos < B)
        tl.store(StateAccepted + slot * B + pos, accepted, pos < B)
        tl.store(StateValid + slot * B + pos, pos < B - m, pos < B)
        tl.store(Sampled + decode * B + pos, tl.where(pos < m, old, 0), pos < B)
        tl.store(NumSampled + decode, m)
        tl.store(StateM + slot, tl.load(Pending + row))
        tl.store(StateSteps + slot, tl.load(Steps + row))
        tl.store(StateBudgets + slot, tl.load(Budgets + row))
        tl.store(StateOffsets + slot, tl.load(Offsets + row))


class RollingGPUState:
    def __init__(self, sampler):
        states = sampler.diffusion_states
        n, v, device = states.max_num_reqs, sampler.vocab_size, states.device
        if not 1 <= sampler.canvas_length <= 256 or v >= 2**28:
            raise ValueError("GPU rolling RNG requires B<=256 and vocab<2**28")
        self.seeds = torch.zeros(n, device=device, dtype=torch.int64)
        self.offsets = torch.zeros_like(self.seeds)
        self.budgets = torch.full_like(self.seeds, 2**31 - 1)
        self.stop_flags = torch.zeros(n, v, device=device, dtype=torch.bool)
        self.workspaces = {}
        self.pool = torch.cuda.graph_pool_handle()

    def add_request(self, slot, seed, budget, stops):
        self.seeds[slot] = seed if seed < 2**63 else seed - 2**64
        self.offsets[slot] = 0
        self.budgets[slot] = budget
        self.stop_flags[slot].zero_()
        if stops:
            self.stop_flags[slot, list(stops)] = True

    def run(self, sampler, logits, slots, decode):
        # A fixed shared limit keeps collective shapes identical across TP ranks
        # without reading GPU state or querying per-rank free memory each step.
        group = sampler.rolling_config.rolling_sampler_max_batch_size
        b = sampler.canvas_length
        for start in range(0, len(slots), group):
            end = min(start + group, len(slots))
            self._run_tile(
                sampler,
                logits[start * b : end * b],
                slots[start:end],
                decode[start:end],
            )

    def _run_tile(self, sampler, logits, slots, decode):
        cfg = sampler.rolling_config
        key = (
            len(slots),
            cfg.sampler,
            cfg.rolling_sampler_cudagraphs,
            cfg.greedy,
            cfg.commit_argmax,
            cfg.rolling_temperature_schedule,
            cfg.t_min,
            cfg.t_max,
        )
        if key not in self.workspaces:
            self.workspaces[key] = RollingGPUWorkspace(self, sampler, len(slots))
        ws = self.workspaces[key]
        ws.slots.copy_(slots)
        ws.decode.copy_(decode)
        if cfg.rolling_sampler_cudagraphs:
            ws.logits.copy_(logits)
            if ws.graph is None:
                # Warmup and capture read state but do not mutate it. Only the
                # finalizer below advances requests/counters, once per real step.
                stream = torch.cuda.Stream(device=logits.device)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        ws.compute(ws.logits)
                    ws.graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(ws.graph, pool=self.pool):
                        ws.outputs = ws.compute(ws.logits)
                torch.cuda.current_stream().wait_stream(stream)
            ws.graph.replay()
            outputs = ws.outputs
        else:
            outputs = ws.compute(logits)
        old, m, tokens, accepted, pending, steps, budgets, soft = outputs
        if sampler.tp_size > 1:
            # Keep the collective outside the private graph; vLLM owns its
            # communication/capture lifecycle. Both ranks take the same path.
            soft = torch.ops.vllm.all_reduce(soft, group_name=sampler.tp_group_name)
        states = sampler.diffusion_states
        b, hidden = sampler.canvas_length, soft.shape[-1]
        _finish[(len(slots), triton.cdiv(b * hidden, 1024))](
            ws.slots,
            ws.decode,
            old,
            tokens,
            accepted,
            m,
            pending,
            steps,
            budgets,
            ws.next_offsets,
            soft,
            sampler.normalizer,
            states.canvas,
            states.rolling_accepted,
            states.encode_prefix_len,
            states.step,
            states.self_conditioning_valid,
            states.self_conditioning_embeds,
            self.budgets,
            self.offsets,
            sampler.req_states.draft_tokens,
            sampler._sampled,
            sampler._num_sampled,
            b,
            hidden,
            sampler.req_states.draft_tokens.stride(0),
            1024,
            triton.next_power_of_2(b),
        )


class RollingGPUWorkspace:
    def __init__(self, owner, sampler, n):
        self.owner, self.sampler = owner, sampler
        b, v, device = (
            sampler.canvas_length,
            sampler.vocab_size,
            sampler.embed_weight.device,
        )
        self.slots = torch.empty(n, device=device, dtype=torch.int64)
        self.decode = torch.empty_like(self.slots)
        self.noise = torch.empty(n, b, device=device, dtype=torch.int64)
        self.next_offsets = torch.empty_like(self.slots)
        self.sample_scores = torch.empty(n * b, triton.cdiv(v, 4096), device=device)
        self.sample_choices = torch.empty_like(self.sample_scores, dtype=torch.int64)
        self.logits = (
            torch.empty(n * b, v, device=device, dtype=torch.float32)
            if sampler.rolling_config.rolling_sampler_cudagraphs
            else None
        )
        self.graph = None
        self.outputs = None

    def compute(self, logits):
        from .diffusion_gemma_rolling_batched import (
            rolling_route,
            rolling_statistics_fused,
        )

        sampler, owner = self.sampler, self.owner
        cfg, states = sampler.rolling_config, sampler.diffusion_states
        b = sampler.canvas_length
        m = states.encode_prefix_len[self.slots]
        step = states.step[self.slots]
        old = states.canvas[self.slots]
        budgets = owner.budgets[self.slots] - m
        rolling_noise(
            owner.seeds,
            owner.offsets,
            self.slots,
            m,
            self.noise,
            self.next_offsets,
            sampler.vocab_size,
        )
        if cfg.rolling_temperature_schedule == "position":
            temperature = torch.linspace(cfg.t_min, cfg.t_max, b, device=logits.device)
            temperature = temperature.repeat(logits.shape[0] // b)
        else:
            temperature = cfg.t_min + (cfg.t_max - cfg.t_min) * (
                (states.max_denoising_steps - torch.where(m > 0, 0, step))
                / states.max_denoising_steps
            )
            temperature = temperature.repeat_interleave(b)
        entropy, predicted, local_probs = rolling_statistics_fused(
            logits,
            temperature,
            conditioning_dtype=sampler.embed_weight.dtype,
            vocab_start=sampler.sc_vocab_start,
            vocab_end=sampler.sc_vocab_end,
        )
        argmax_tokens = predicted.view(-1, b)
        if not cfg.greedy:
            predicted = rolling_categorical(
                logits,
                temperature,
                owner.seeds,
                owner.offsets,
                self.slots,
                b,
                self.sample_scores,
                self.sample_choices,
            )
        tokens, accepted, _valid, pending, steps, _gather = rolling_route(
            old,
            states.rolling_accepted[self.slots],
            entropy.view(-1, b),
            predicted.view(-1, b),
            self.noise,
            m,
            step,
            budgets,
            None,
            min_shift=cfg.min_shift,
            gamma=cfg.gamma,
            max_steps=states.max_denoising_steps,
            frozen=cfg.sampler == "frozen_rolling_eb",
            renoise=cfg.renoise,
            stop_flags=owner.stop_flags[self.slots],
            commit_argmax=cfg.commit_argmax,
            argmax_tokens=argmax_tokens,
        )
        soft = (
            local_probs
            @ sampler.embed_weight[: sampler.sc_vocab_end - sampler.sc_vocab_start]
        )
        return old, m, tokens, accepted, pending, steps, budgets, soft
