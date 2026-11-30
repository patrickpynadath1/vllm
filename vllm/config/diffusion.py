# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration for discrete diffusion (dLLM) models."""

from typing import Literal

from pydantic import Field

from vllm.config.utils import config


@config
class DiffusionConfig:
    """Configuration for discrete diffusion language models (dLLMs).

    dLLMs generate tokens via iterative denoising over a fixed-length canvas
    rather than left-to-right autoregressive decoding. They reuse the
    speculative-decoding data path (draft token ids, scheduled spec decode
    tokens) with overloaded semantics for block-based generation.
    """

    canvas_length: int = Field(default=None, gt=0)  # type: ignore[assignment]
    """Length of the denoising canvas (block).  Also determines the number of
    speculative tokens scheduled per step."""

    sampler: Literal["default", "res", "frozen_res"] = "default"
    """Sampling algorithm; default retains the stock DiffusionGemma sampler."""
    min_shift: int = Field(default=32, gt=0)
    """Minimum contiguous accepted prefix that triggers a rolling commit."""
    gamma: float = Field(default=0.1, ge=0)
    """Entropy budget for selecting accepted RES positions."""
    t_min: float = Field(default=0.4, gt=0)
    """Minimum RES sampling temperature."""
    t_max: float = Field(default=0.8, gt=0)
    """Maximum RES sampling temperature."""
    res_temperature_schedule: Literal["position", "temporal"] = "position"
    """RES canvas temperature schedule: 'position' linearly interpolates from
    t_min at the first canvas slot to t_max at the last; 'temporal' decays
    across denoising steps from t_max to t_min over max_denoising_steps."""
    commit_argmax: bool = False
    """Finalize each selected rolling prefix with argmax; canvas updates may sample."""
    greedy: bool = True
    """Use argmax canvas updates instead of stochastic categorical draws."""
    renoise: bool = True
    """Replace rejected canvas positions with random tokens."""
    res_sampler_impl: Literal["eager", "batched", "fused"] = "eager"
    """Execution path for RES routing and statistics."""
    res_gpu_rng: bool = False
    """Use persistent GPU RES state and categorical random sampling."""
    res_sampler_cudagraphs: bool = False
    """Capture sampler operations separately from model CUDA graphs."""
    res_sampler_max_batch_size: int = Field(default=4, gt=0)
    """Maximum requests per GPU RES sampler tile; identical across TP ranks."""

    max_denoising_steps: int | None = None
    """Maximum number of denoising iterations per canvas block.
    If not set, read from the model's generation_config.json."""
