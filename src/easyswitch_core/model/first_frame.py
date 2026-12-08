# Adapted for EasySwitch inference.
"""Normalize a keyframe in the H3 video latent space."""
from __future__ import annotations


import torch


def normalize_video_latent(latent: torch.Tensor, config: dict) -> torch.Tensor:
    mean = torch.tensor(config["latents_mean"], dtype=torch.float32, device=latent.device)
    std = torch.tensor(config["latents_std"], dtype=torch.float32, device=latent.device)
    if mean.numel() != latent.shape[1] or std.shape != mean.shape or (std <= 0).any():
        raise ValueError("invalid H3 visual latent normalization")
    return (latent.float() - mean.view(1, -1, 1, 1, 1)) / std.view(1, -1, 1, 1, 1)
