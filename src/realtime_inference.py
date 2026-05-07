"""Real-time inference for clinical decision support.

Once trained, the PINN forward pass is a fixed-cost MLP evaluation. With
half-precision weights and TorchScript compilation, the entire vascular
domain can be queried at clinically useful resolution in well under one
second on a consumer GPU, making the model suitable for intra-procedural
visualization.
"""
from __future__ import annotations

from pathlib import Path

import torch


class RealtimeInferenceEngine:
    """Wraps a trained PINN for low-latency point-cloud evaluation."""

    def __init__(self, checkpoint_path: Path, device: str = "cuda", half: bool = True):
        self.device = torch.device(device)
        self.model = torch.jit.load(str(checkpoint_path), map_location=self.device)
        if half and self.device.type == "cuda":
            self.model = self.model.half()
        self.half = half
        self.model.eval()

    @torch.inference_mode()
    def query(self, points: torch.Tensor) -> torch.Tensor:
        """Evaluate (u, v, w, p) at the supplied (N, 4) coordinates."""
        points = points.to(self.device)
        if self.half and self.device.type == "cuda":
            points = points.half()
        out = self.model(points)
        return out.float().cpu()
