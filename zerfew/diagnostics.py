"""Entropy / collapse diagnostics that gate Stage 2."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch


def entropy(probs: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return -(probs * torch.log(probs + eps)).sum(dim=-1)


def normalized_entropy(probs: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    num_classes = probs.size(-1)
    return entropy(probs, eps=eps) / math.log(num_classes)


@dataclass
class Diagnostics:
    h_mean: float
    h_norm: float
    collapse_ratio: float
    pred_counts: list
    trigger_stage2: bool
    tau1: float

    def as_dict(self) -> dict:
        return {
            "h_mean": self.h_mean,
            "h_norm": self.h_norm,
            "collapse_ratio": self.collapse_ratio,
            "pred_counts": self.pred_counts,
            "trigger_stage2": self.trigger_stage2,
            "tau1": self.tau1,
        }


def compute_diagnostics(
    beliefs: torch.Tensor,
    tau1: float = 0.55,
) -> Diagnostics:
    pred = beliefs.argmax(dim=-1).detach().cpu().numpy()
    num_classes = beliefs.size(1)
    h_mean = float(entropy(beliefs).mean().item())
    h_norm = h_mean / math.log(num_classes)
    counts = np.bincount(pred, minlength=num_classes)
    collapse = float(counts.max() / max(len(pred), 1))
    trigger = bool(h_norm > tau1 or collapse > tau1)
    return Diagnostics(
        h_mean=h_mean,
        h_norm=h_norm,
        collapse_ratio=collapse,
        pred_counts=counts.tolist(),
        trigger_stage2=trigger,
        tau1=tau1,
    )


def uncertainty_score(beliefs: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Rank score: entropy × (1 − max belief)."""
    h = entropy(beliefs, eps=eps)
    max_b = beliefs.max(dim=-1).values
    return h * (1.0 - max_b)
