# RES for DiffusionGemma

RES (Rolling Entropy Sampler) is the training-free sampler from the paper
["RES: Accelerating Diffusion Language Models with Rolling Entropy Sampling"](https://arxiv.org/abs/2611.29066).

This branch adds `res` and `frozen_res` to vLLM v0.29.0
(base `98dff2a81d747d1dba01a47f939f48c3526d4206`).

Use the pinned CUDA 12.9 vLLM wheel for compiled resources. Setup, serving
configs, reference comparisons, tests, and measured results live in the
[eval repository](https://github.com/patrickpynadath1/dllm_sampler_evals/tree/main/experiments/vllm_rolling).

## Algorithm overview

Each decode forward processes exactly `B` queries in a single merged pass:
a causal prefix of length `m` (selected on the preceding step) plus a
bidirectional suffix of length `B - m`. Only the causal prefix K/V become
persistent. Accepted tokens are not frozen in `res`; commitment triggers once
the contiguous accepted prefix reaches `min_shift`. Temperature increases
linearly with canvas position from `t_min` (0.4) to `t_max` (0.8).
`commit_argmax` optionally finalizes selected prefixes deterministically while
keeping stochastic canvas updates.

Both **FlashAttention 4 (`FLASH_ATTN`, recommended on Hopper/Blackwell)** via
PrefixLM per-token range masks and **Triton (`TRITON_ATTN`)** are supported.
When `res_gpu_rng=True` and `res_sampler_impl="fused"`, RES uses a two-pass
fused Triton logits kernel (`diffusion_gemma_res_fused.py`) and pinned UVA
staging so per-step latency matches or beats stock DiffusionGemma.

## Key options (`DiffusionConfig`)

| Option | Default | Description |
| --- | --- | --- |
| `sampler` | `"default"` | `"default"` (stock), `"res"`, or `"frozen_res"` |
| `min_shift` | `32` | Minimum contiguous accepted prefix length for a rolling commit |
| `gamma` | `0.1` | Entropy budget for entropy-bound position selection |
| `t_min` / `t_max` | `0.4` / `0.8` | Sampling temperature bounds across the canvas |
| `res_temperature_schedule` | `"position"` | `"position"` (linear across canvas) or `"temporal"` |
| `greedy` | `True` | Argmax canvas updates (`False` for stochastic draws) |
| `renoise` | `True` | Replace rejected canvas positions with random tokens |
| `commit_argmax` | `False` | Finalize committed prefix with argmax before EOS clipping |
| `res_sampler_impl` | `"eager"` | `"eager"`, `"batched"`, or `"fused"` |
| `res_gpu_rng` | `False` | Persistent GPU RES state and Philox categorical sampling |
| `res_sampler_cudagraphs` | `False` | Optional sampler CUDA graph capture |
| `res_sampler_max_batch_size` | `4` | Max requests per GPU RES sampler tile |
