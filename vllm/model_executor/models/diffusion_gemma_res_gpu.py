# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent GPU RES state and graph-capturable Philox draws."""

import torch

from vllm.triton_utils import tl, triton

from .diffusion_gemma_res_fused import TILE


@triton.jit
def _res_noise(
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


def res_noise(seeds, offsets, slots, m, noise, next_offsets, vocab):
    b = noise.shape[1]
    if not 1 <= b <= 256 or not 0 < vocab < 2**28:
        raise ValueError("Exact GPU randint currently requires B<=256 and vocab<2**28")
    _res_noise[(len(slots),)](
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
    row64 = row.to(tl.int64)
    slot = tl.load(Slots + row).to(tl.int64)
    m = tl.load(M + row)
    m64 = m.to(tl.int64)
    x = tile * BLOCK + tl.arange(0, BLOCK)
    x64 = x.to(tl.int64)
    q, h = x64 // H, x64 % H
    valid = q < B - m64
    soft = tl.load(
        Soft + (row64 * B + q + m64) * H + h, (x < B * H) & valid, other=0
    ).to(tl.float32)
    scale = tl.load(Normalizer).to(tl.float32)
    # Eager multiplies BF16 soft embeddings and rounds before float32 storage.
    soft = (soft * scale).to(Soft.dtype.element_ty)
    tl.store(StateSoft + (slot * B) * H + x64, soft, x < B * H)
    if tile == 0:
        pos = tl.arange(0, TOKEN_BLOCK)
        token = tl.load(Tokens + row64 * B + pos, pos < B, other=0)
        old = tl.load(Old + row64 * B + pos, pos < B, other=0)
        accepted = tl.load(Accepted + row64 * B + pos, pos < B, other=0)
        decode = tl.load(Decode + row).to(tl.int64)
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


class RESGPUState:
    def __init__(self, sampler):
        states = sampler.diffusion_states
        n, v, device = states.max_num_reqs, sampler.vocab_size, states.device
        b = sampler.canvas_length
        if not 1 <= b <= 256 or v >= 2**28:
            raise ValueError("GPU RES RNG requires B<=256 and vocab<2**28")
        self.seeds = torch.zeros(n, device=device, dtype=torch.int64)
        self.offsets = torch.zeros_like(self.seeds)
        self.budgets = torch.full_like(self.seeds, 2**31 - 1)
        self.stop_flags = torch.zeros(n, v, device=device, dtype=torch.bool)
        max_tile = sampler.res_config.res_sampler_max_batch_size
        self._shared_partials = torch.empty(
            max_tile * b, triton.cdiv(v, TILE) * 8, device=device, dtype=torch.float32
        )
        self._shared_logits = (
            torch.empty(max_tile * b, v, device=device, dtype=torch.float32)
            if sampler.res_config.res_sampler_cudagraphs
            else None
        )
        self.workspaces = {}
        self.pool = torch.cuda.graph_pool_handle()

    def add_request(self, slot, seed, budget, stops):
        self.seeds[slot] = seed if seed < 2**63 else seed - 2**64
        self.offsets[slot] = 0
        self.budgets[slot] = budget
        self.stop_flags[slot].zero_()
        if stops:
            vocab = self.stop_flags.shape[1]
            valid_stops = [s for s in stops if 0 <= s < vocab]
            if valid_stops:
                self.stop_flags[slot, valid_stops] = True

    def run(self, sampler, logits, slots, decode):
        # A fixed shared limit keeps collective shapes identical across TP ranks
        # without reading GPU state or querying per-rank free memory each step.
        group = sampler.res_config.res_sampler_max_batch_size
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
        cfg = sampler.res_config
        key = (
            len(slots),
            cfg.sampler,
            cfg.res_sampler_cudagraphs,
            cfg.greedy,
            cfg.commit_argmax,
            cfg.res_temperature_schedule,
            cfg.t_min,
            cfg.t_max,
        )
        if key not in self.workspaces:
            self.workspaces[key] = RESGPUWorkspace(self, sampler, len(slots))
        ws = self.workspaces[key]
        ws.slots.copy_(slots)
        ws.decode.copy_(decode)
        if cfg.res_sampler_cudagraphs:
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
            states.res_accepted,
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


class RESGPUWorkspace:
    def __init__(self, owner, sampler, n):
        self.owner, self.sampler = owner, sampler
        b, device = sampler.canvas_length, sampler.embed_weight.device
        rows = n * b
        assert rows <= owner._shared_partials.shape[0], (
            f"Tile rows ({rows}) exceed shared partials capacity "
            f"({owner._shared_partials.shape[0]})"
        )
        self.slots = torch.empty(n, device=device, dtype=torch.int64)
        self.decode = torch.empty_like(self.slots)
        self.noise = torch.empty(n, b, device=device, dtype=torch.int64)
        self.next_offsets = torch.empty_like(self.slots)
        self.partials = owner._shared_partials[:rows]
        self.logits = (
            owner._shared_logits[:rows] if owner._shared_logits is not None else None
        )
        cfg = sampler.res_config
        self._pos_temperature = (
            torch.linspace(cfg.t_min, cfg.t_max, b, device=device).repeat(n)
            if cfg.res_temperature_schedule == "position"
            else None
        )
        self.graph = None
        self.outputs = None

    def compute(self, logits):
        from .diffusion_gemma_res_batched import res_route
        from .diffusion_gemma_res_fused import res_sample_fused

        sampler, owner = self.sampler, self.owner
        cfg, states = sampler.res_config, sampler.diffusion_states
        b = sampler.canvas_length
        m = states.encode_prefix_len[self.slots]
        step = states.step[self.slots]
        old = states.canvas[self.slots]
        budgets = owner.budgets[self.slots] - m
        res_noise(
            owner.seeds,
            owner.offsets,
            self.slots,
            m,
            self.noise,
            self.next_offsets,
            sampler.vocab_size,
        )
        if self._pos_temperature is not None:
            temperature = self._pos_temperature
        else:
            temperature = cfg.t_min + (cfg.t_max - cfg.t_min) * (
                (states.max_denoising_steps - torch.where(m > 0, 0, step))
                / states.max_denoising_steps
            )
            temperature = temperature.repeat_interleave(b)
        entropy, argmax, predicted, local_probs = res_sample_fused(
            logits,
            temperature,
            owner.seeds,
            owner.offsets,
            self.slots,
            b,
            self.partials,
            sample=not cfg.greedy,
            conditioning_dtype=sampler.embed_weight.dtype,
            vocab_start=sampler.sc_vocab_start,
            vocab_end=sampler.sc_vocab_end,
        )
        argmax_tokens = argmax.view(-1, b)
        tokens, accepted, _valid, pending, steps, _gather = res_route(
            old,
            states.res_accepted[self.slots],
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
            frozen=cfg.sampler == "frozen_res",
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
