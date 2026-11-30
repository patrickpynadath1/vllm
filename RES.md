# RES: Rolling Entropy Sampling for DiffusionGemma in vLLM

Implementation of **RES (Rolling Entropy Sampler)** from
["RES: Accelerating Diffusion Language Models with Rolling Entropy Sampling"](https://arxiv.org/abs/2611.29066)
on top of vLLM v0.29.0 (base commit `98dff2a81d747d1dba01a47f939f48c3526d4206`).

Evaluation harness, parity/unit tests, and reproduction scripts live in
[patrickpynadath1/res-evals](https://github.com/patrickpynadath1/res-evals).

---

## Quickstart

### 1. Install (CUDA 12.9 + prebuilt vLLM 0.29.0 resources)

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install \
  https://github.com/vllm-project/vllm/releases/download/v0.29.0/vllm-0.29.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl \
  torch==2.13.0+cu129 transformers==5.17.0 accelerate==1.15.0 \
  --torch-backend=cu129

# Overlay this branch (keeps compiled extensions from the wheel):
VLLM_USE_PRECOMPILED=1 uv pip install --no-build-isolation --no-deps -e .

# Optional (recommended on Hopper H100/H200): enable native zero-overhead SM90
# FA4 prefix-causal R2P attention + SWA fix in the wheel's bundled FA4 kernel:
python tools/patch_fa4_sm90_res.py
```

### 2. Python Offline Inference (`LLM`)

```python
from vllm import LLM, SamplingParams

# BF16: "google/diffusiongemma-26B-A4B-it"
# FP8:  "RedHatAI/diffusiongemma-26B-A4B-it-FP8-dynamic"
llm = LLM(
    model="google/diffusiongemma-26B-A4B-it",
    dtype="bfloat16",
    max_model_len=65536,
    max_num_seqs=8,
    enable_prefix_caching=False,
    attention_backend="FLASH_ATTN",  # FA4 on Hopper/Blackwell; use TRITON_ATTN on Ampere/Ada
    limit_mm_per_prompt={"image": 0, "video": 0},
    diffusion_config={
        "canvas_length": 256,
        "max_denoising_steps": 48,
        "sampler": "res",
        "min_shift": 32,
        "gamma": 0.1,
        "t_min": 0.4,
        "t_max": 0.8,
        "res_temperature_schedule": "position",
        "greedy": False,
        "renoise": True,
        "res_sampler_impl": "fused",
        "res_gpu_rng": True,
        "res_sampler_max_batch_size": 16,
    },
)

outputs = llm.generate(
    ["Explain why rolling commitment accelerates block diffusion language models."],
    SamplingParams(max_tokens=4096),
)
print(outputs[0].outputs[0].text)
```

### 3. OpenAI-Compatible Server (`vllm serve`)

```bash
vllm serve RedHatAI/diffusiongemma-26B-A4B-it-FP8-dynamic \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --max-num-seqs 16 \
  --no-enable-prefix-caching \
  --attention-backend FLASH_ATTN \
  --limit-mm-per-prompt '{"image": 0, "video": 0}' \
  --diffusion-config '{"canvas_length": 256, "max_denoising_steps": 48, "sampler": "res", "min_shift": 32, "gamma": 0.1, "t_min": 0.4, "t_max": 0.8, "res_temperature_schedule": "position", "greedy": false, "renoise": true, "res_sampler_impl": "fused", "res_gpu_rng": true, "res_sampler_max_batch_size": 16}'
```

---

## Measured Results (1× NVIDIA H200)

### 5-Seed Quality & Wall-Clock Speedup (BF16, `B=8`, 60k max tokens, thinking mode)

![5-Seed Quality vs Throughput on GPQA Diamond, LiveCodeBench v6, and IFEval Thinking](https://raw.githubusercontent.com/patrickpynadath1/res-evals/main/runs/h200_batch/plots/evals_quality_vs_speed.png)

| Benchmark | Stock | Unified EB | Rolling (RES) | RES vs Unified EB | RES vs Stock |
|---|---|---|---|---|---|
| **GPQA Diamond** (`198 × 5`) | `69.5% ± 1.3%` · 1,384 tok/s | `69.1% ± 0.6%` · 1,876 tok/s | **`68.7% ± 1.2%` · 2,706 tok/s** (23.7 TPF) | **1.44× tok/s** (1.53× wall) | **2.51× wall** *(0 vs 18 loops)* |
| **LiveCodeBench v6** (`175 × 5`) | `63.4% ± 1.1%` · 1,322 tok/s | `64.3% ± 0.6%` · 1,919 tok/s | **`61.0% ± 1.0%` · 2,742 tok/s** (26.5 TPF) | **1.43× tok/s** (1.49× wall) | **2.49× wall** *(0 vs 22 loops)* |
| **IFEval Thinking** (`541 × 5`) | `94.6% ± 0.1%` · 2,141 tok/s | `94.4% ± 0.3%` · 2,144 tok/s | **`94.1% ± 0.2%` · 3,266 tok/s** (23.6 TPF) | **1.52× tok/s** (1.57× wall) | **1.68× wall** (1.53× tok/s) |

*(Mean ± 1 SE across 5 seeds. On 60k-context GPQA and LiveCodeBench v6, Stock hit degenerate 60k repetition loops on 18/990 and 22/875 runs respectively; RES had 0.)*

### PG-19 Batch Scaling (1× H200, 8,192 output tokens, 3-run means)

![PG-19 FP8 Batch Scaling (B=1 to 64)](https://raw.githubusercontent.com/patrickpynadath1/res-evals/main/runs/h200_batch/plots/pg19_fp8.png)

![PG-19 BF16 Batch Scaling (B=1 to 64)](https://raw.githubusercontent.com/patrickpynadath1/res-evals/main/runs/h200_batch/plots/pg19_bf16.png)

| Precision | Batch Size | Stock (17.5 TPF) | Rolling (RES, 25.3 TPF) | Speedup vs Stock | Step Time (Stock vs RES) |
|---|---:|---:|---:|---:|---|
| **FP8** | `B=1` | 1,686 tok/s | **2,142 tok/s** | **1.27×** *(1.37× vs unpatched)* | 10.4 ms vs 11.8 ms |
| **FP8** | `B=16` | 3,011 tok/s | **4,215 tok/s** | **1.40×** | 90.7 ms vs 92.3 ms (+1.8%) |
| **FP8** | `B=64` | 3,148 tok/s | **4,455 tok/s** | **1.42×** *(1.48× vs unpatched)* | 344.1 ms vs 345.1 ms (**+0.3%**) |
| **BF16** | `B=1` | 1,596 tok/s | **1,917 tok/s** | **1.20×** *(1.40× vs unpatched)* | 11.0 ms vs 13.2 ms |
| **BF16** | `B=16` | 2,574 tok/s | **3,605 tok/s** | **1.40×** | 106.1 ms vs 107.9 ms (+1.7%) |
| **BF16** | `B=64` | 2,722 tok/s | **3,805 tok/s** | **1.40×** *(1.45× vs unpatched)* | 398.0 ms vs 404.0 ms (+1.5%) |

<details>
<summary>12-Arm IFEval Thinking Ablation (BF16, B=16)</summary>

![12-Arm IFEval Thinking Ablation](https://raw.githubusercontent.com/patrickpynadath1/res-evals/main/runs/h200_batch/plots/ifeval_12arm_ablation.png)

</details>

---

## How It Works

- **Single merged decode pass:** Each forward processes `B` queries — a causal prefix of length `m` (committed from the previous step and written to persistent KV cache) plus a bidirectional suffix of length `B - m` (ephemeral).
- **Attention backends:**
  - `FLASH_ATTN` (requires FA4; Hopper/Blackwell): automatically detects and uses the zero-overhead SM90 R2P `dynamic_causal` (`2 + m`) path when `tools/patch_fa4_sm90_res.py` is applied, and automatically falls back to FA4's `mm_prefix_mask_mod` otherwise.
  - `TRITON_ATTN`: works on any CUDA GPU (including Ampere/Ada where FA4 is unavailable) with unified per-query sliding-window attention parity.
- **Two-pass fused Triton sampler (`diffusion_gemma_res_fused.py`):** Reads `[rows, vocab]` logits from HBM only twice to compute fp32 entropy, argmax, Philox Gumbel-max categorical draw, and self-conditioning probabilities. Enabled for RES via `res_sampler_impl="fused", res_gpu_rng=True`, and also enabled by default for stock DiffusionGemma (`sampler="default"`, disable with `VLLM_DG_FUSED_SAMPLER=0`).
- **Constraints:** `max_model_len >= prompt_len + max_tokens + B`; `logprobs` is not supported with RES; stochastic `batched`/`fused` RES requires `res_gpu_rng=True`.

---

## `DiffusionConfig` Options

| Option | Default | Description |
| --- | --- | --- |
| `sampler` | `"default"` | `"default"` (stock), `"res"`, or `"frozen_res"` |
| `min_shift` | `32` | Minimum contiguous accepted prefix length to trigger a rolling commit |
| `gamma` | `0.1` | Entropy budget for entropy-bound position selection |
| `t_min` / `t_max` | `0.4` / `0.8` | Sampling temperature bounds |
| `res_temperature_schedule` | `"position"` | `"position"` (linear `t_min` → `t_max` across canvas) or `"temporal"` |
| `greedy` | `True` | Argmax canvas updates (`False` for stochastic categorical draws) |
| `renoise` | `True` | Replace rejected canvas positions with random tokens |
| `commit_argmax` | `False` | Finalize committed prefix with argmax while keeping stochastic canvas updates |
| `res_sampler_impl` | `"eager"` | `"eager"`, `"batched"`, or `"fused"` (recommended) |
| `res_gpu_rng` | `False` | Persistent GPU RES state and Philox RNG (`True` recommended with `"fused"`) |
| `res_sampler_cudagraphs` | `False` | Optional sampler CUDA graph capture (usually leave `False`) |
| `res_sampler_max_batch_size` | `4` | Max requests per GPU RES sampler tile (set to `16` for H100/H200) |
