"""Uncertainty-weighted data assimilation for hybrid PINNs.

The hybrid loss combines physics residuals with a measurement term:

    L_data = (1/N) Σ_k (1/σ_k²) ||u_θ(x_k) − ū_k||²

Each measurement carries its own variance σ_k², so dense, low-noise regions
(e.g., interior 4D-flow MRI voxels) contribute more than sparse, noisy ones.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Measurement:
    """A single experimental velocity measurement.

    Attributes:
        position:  (3,) tensor — spatial coordinate in meters.
        velocity:  (3,) tensor — measured velocity vector in m/s.
        sigma:     scalar tensor — standard deviation of the measurement.
        modality:  source modality, e.g. "4d-flow-mri" or "doppler".
    """

    position: torch.Tensor
    velocity: torch.Tensor
    sigma: torch.Tensor
    modality: str


def data_loss(
    predictions: torch.Tensor,
    measurements: torch.Tensor,
    sigmas: torch.Tensor,
) -> torch.Tensor:
    """Inverse-variance weighted MSE between predictions and measurements.

    Args:
        predictions:  (N, 3) — network velocity at measurement locations.
        measurements: (N, 3) — measured velocities.
        sigmas:       (N,)   — per-measurement standard deviations.

    Returns:
        Scalar tensor — average inverse-variance weighted squared error.
    """
    weights = 1.0 / (sigmas ** 2 + 1e-12)
    sq_err = (predictions - measurements).pow(2).sum(dim=-1)
    return (weights * sq_err).mean()
