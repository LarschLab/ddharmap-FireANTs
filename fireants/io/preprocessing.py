"""Shared intensity preprocessing helpers for ANTs-like workflows."""

from __future__ import annotations

from typing import Optional

import torch
from skimage.exposure import match_histograms


def normalize_tensor(array: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Normalize a tensor to [0, 1] without changing device or dtype."""
    min_value = array.amin()
    max_value = array.amax()
    denom = max_value - min_value
    if torch.abs(denom).detach().cpu().item() < eps:
        return torch.zeros_like(array)
    return (array - min_value) / denom


def winsorize_tensor(
    array: torch.Tensor,
    lower: float,
    upper: float,
    max_samples: Optional[int] = 1_000_000,
) -> torch.Tensor:
    """Clamp tensor intensities to quantiles, sampling large tensors on CPU."""
    if not 0.0 <= float(lower) < float(upper) <= 1.0:
        raise ValueError("winsorize quantiles must satisfy 0 <= lower < upper <= 1")

    sample = array.detach().float().cpu().flatten()
    if max_samples is not None and sample.numel() > max_samples:
        step = (sample.numel() + max_samples - 1) // max_samples
        sample = sample[::step]
    lo = torch.quantile(sample, float(lower)).item()
    hi = torch.quantile(sample, float(upper)).item()
    if hi <= lo:
        return array
    return torch.clamp(array, min=lo, max=hi)


def histogram_match_tensor(source: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Match source intensity histogram to reference per batch and channel."""
    if source.ndim < 4 or reference.ndim < 4:
        raise ValueError("histogram matching expects tensors shaped [B, C, *spatial]")
    if source.shape[:2] != reference.shape[:2]:
        if reference.shape[0] != 1 or source.shape[1] != reference.shape[1]:
            raise ValueError("source and reference must have compatible batch/channel dimensions")

    source_cpu = source.detach().float().cpu()
    reference_cpu = reference.detach().float().cpu()
    matched = torch.empty_like(source_cpu)
    for batch_index in range(source_cpu.shape[0]):
        ref_batch_index = 0 if reference_cpu.shape[0] == 1 else batch_index
        for channel_index in range(source_cpu.shape[1]):
            matched_np = match_histograms(
                source_cpu[batch_index, channel_index].numpy(),
                reference_cpu[ref_batch_index, channel_index].numpy(),
                channel_axis=None,
            )
            matched[batch_index, channel_index] = torch.from_numpy(matched_np)
    return matched.to(device=source.device, dtype=source.dtype)


def preprocess_pair_tensors(
    fixed: torch.Tensor,
    moving: torch.Tensor,
    *,
    winsorize_lower: Optional[float] = None,
    winsorize_upper: Optional[float] = None,
    histogram_matching: bool = False,
    normalize: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply ANTs-style pair preprocessing to fixed and moving tensors."""
    if winsorize_lower is not None or winsorize_upper is not None:
        if winsorize_lower is None or winsorize_upper is None:
            raise ValueError("both winsorize_lower and winsorize_upper are required")
        fixed = winsorize_tensor(fixed, float(winsorize_lower), float(winsorize_upper))
        moving = winsorize_tensor(moving, float(winsorize_lower), float(winsorize_upper))
    if histogram_matching:
        moving = histogram_match_tensor(moving, fixed)
    if normalize:
        fixed = normalize_tensor(fixed)
        moving = normalize_tensor(moving)
    return fixed, moving
