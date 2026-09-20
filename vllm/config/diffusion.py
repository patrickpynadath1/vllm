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

    sampler: Literal["default", "rolling_eb", "frozen_rolling_eb"] = "default"
    """Sampling algorithm; default retains the stock DiffusionGemma sampler."""
    min_shift: int = Field(default=32, gt=0)
    """Minimum contiguous accepted prefix that triggers a rolling commit."""
    gamma: float = Field(default=0.1, ge=0)
    """Entropy budget for selecting accepted rolling positions."""
    t_min: float = Field(default=0.4, gt=0)
    """Minimum rolling sampling temperature."""
    t_max: float = Field(default=0.8, gt=0)
    """Maximum rolling sampling temperature."""
    rolling_temperature_schedule: Literal["position", "temporal"] = "position"
    """Rolling canvas temperature: t_min at the first slot, t_max at the last."""
    commit_argmax: bool = False
    """Finalize each selected rolling prefix with argmax; canvas updates may sample."""
    greedy: bool = True
    """Use argmax canvas updates instead of stochastic categorical draws."""
    renoise: bool = True
    """Replace rejected canvas positions with random tokens."""
    rolling_sampler_impl: Literal["eager", "batched", "fused"] = "eager"
    """Execution path for rolling routing and statistics."""
    rolling_gpu_rng: bool = False
    """Use persistent GPU rolling state and categorical random sampling."""
    rolling_sampler_cudagraphs: bool = False
    """Capture sampler operations separately from model CUDA graphs."""
    rolling_sampler_max_batch_size: int = Field(default=4, gt=0)
    """Maximum requests per GPU rolling sampler tile; identical across TP ranks."""

    max_denoising_steps: int | None = None
    """Maximum number of denoising iterations per canvas block.
    If not set, read from the model's generation_config.json."""
