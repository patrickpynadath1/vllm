# REDD for DiffusionGemma

REDD (Rolling Entropy Discrete Denoiser) is the sampler from the paper
"REDD: A Rolling Entropy Discrete Denoiser for Diffusion Language Models".

This branch adds `redd` and `frozen_redd` to vLLM v0.29.0
(base `98dff2a81d747d1dba01a47f939f48c3526d4206`).

Use the pinned CUDA 12.9 vLLM wheel for compiled resources. Setup, serving
configs, reference comparisons, tests, and measured results live in the
[eval repository](https://github.com/patrickpynadath1/dllm_sampler_evals/tree/main/experiments/vllm_rolling).
Its manifest pins the exact commit of this fork; follow its setup instructions.

The implementation changes DiffusionGemma sampling/model state, Triton attention
metadata and kernels, and the scheduler's fixed-canvas allocation guard. Each
step processes exactly B queries: a causal prefix selected on the preceding
step plus a bidirectional suffix. Only causal prefix K/V become persistent.
Accepted tokens need not freeze; commitment requires a contiguous accepted
prefix. Temperature increases linearly with canvas position from 0.4 to 0.8.
`commit_argmax` optionally finalizes selected prefixes deterministically while
keeping stochastic canvas updates.

The optimized path uses fused sampler kernels, persistent GPU state, model
CUDA graphs, TP, paged KV allocation, and async scheduling. Local A6000 tests
and benchmarks have completed. H100 end-to-end validation and tuning remain
outstanding; canceled Modal attempts are not completed H100 results.

This is a research fork, not an upstream contribution. The initial changes were
AI-assisted and preserve the evaluated patch's algorithm, with config field
documentation, type narrowing, and vLLM-compatible Triton imports added during
migration. Cross-project reference tests remain in the eval repository to use its PyTorch oracle.

## Renamed options

Older eval configs used the pre-paper names. Update them as follows:

| Old | New |
| --- | --- |
| `sampler=rolling_eb` | `sampler=redd` |
| `sampler=frozen_rolling_eb` | `sampler=frozen_redd` |
| `rolling_temperature_schedule` | `redd_temperature_schedule` |
| `rolling_sampler_impl` | `redd_sampler_impl` |
| `rolling_gpu_rng` | `redd_gpu_rng` |
| `rolling_sampler_cudagraphs` | `redd_sampler_cudagraphs` |
| `rolling_sampler_max_batch_size` | `redd_sampler_max_batch_size` |
