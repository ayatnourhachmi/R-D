"""Safer unary injection of LLM bundle distributions into BP."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence

import torch

from .diagnostics import normalized_entropy
from .llm import BundleLLM, query_bundle_distribution
from .utils import JsonlCache


@dataclass
class InjectionStats:
    llm_http_calls: int = 0
    bundles_queried: int = 0
    bundles_rejected: int = 0
    bundles_applied: int = 0
    nodes_considered: int = 0
    nodes_injected: int = 0
    nodes_skipped_low_entropy: int = 0
    mean_confidence: float = 0.0
    reject_reasons: List[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "llm_http_calls": self.llm_http_calls,
            "bundles_queried": self.bundles_queried,
            "bundles_rejected": self.bundles_rejected,
            "bundles_applied": self.bundles_applied,
            "nodes_considered": self.nodes_considered,
            "nodes_injected": self.nodes_injected,
            "nodes_skipped_low_entropy": self.nodes_skipped_low_entropy,
            "mean_confidence": self.mean_confidence,
            "reject_reasons": self.reject_reasons[:12],
        }


def apply_bundle_constraints(
    unary: torch.Tensor,
    beliefs_for_gate: torch.Tensor,
    bundles: Sequence[Sequence[int]],
    node_texts: Sequence[str],
    class_names: Sequence[str],
    llm: BundleLLM,
    cache_path: str,
    strength: float,
    n_samples: int = 1,
    entropy_gate: float = 0.40,
    min_confidence: float = 0.05,
    high_entropy_only: bool = True,
    extra_inject_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, InjectionStats]:
    """Mix LLM bundle distributions into unary potentials.

    * ``strength`` is λ. Effective λ on a node is λ × LLM confidence.
    * Only nodes whose current normalized entropy ≥ ``entropy_gate`` are
      updated when ``high_entropy_only`` is True.
    * Malformed LLM distributions are rejected (unary left unchanged).
    """
    cache = JsonlCache(cache_path)
    unary_new = unary.clone()
    stats = InjectionStats()
    h_norm = normalized_entropy(beliefs_for_gate)
    eligible = h_norm >= entropy_gate
    if extra_inject_mask is not None:
        eligible = eligible | extra_inject_mask.to(dtype=torch.bool, device=unary.device)
    confidences: List[float] = []

    for bundle in bundles:
        stats.bundles_queried += 1
        stats.llm_http_calls += max(1, n_samples) if llm.is_live else 0
        pred = query_bundle_distribution(
            llm=llm,
            bundle_nodes=bundle,
            node_texts=node_texts,
            class_names=class_names,
            cache=cache,
            n_samples=n_samples,
        )
        if pred.probs is None:
            stats.bundles_rejected += 1
            stats.reject_reasons.append(pred.reason)
            continue
        if pred.confidence < min_confidence:
            stats.bundles_rejected += 1
            stats.reject_reasons.append("low_confidence")
            continue

        probs = torch.tensor(pred.probs, device=unary.device, dtype=unary.dtype)
        if probs.numel() != unary.size(1):
            stats.bundles_rejected += 1
            stats.reject_reasons.append("wrong_length_tensor")
            continue

        lam = float(strength) * float(pred.confidence)
        lam = float(max(0.0, min(1.0, lam)))
        stats.bundles_applied += 1
        confidences.append(float(pred.confidence))
        touched = False
        for n in bundle:
            n = int(n)
            stats.nodes_considered += 1
            if high_entropy_only and not bool(eligible[n].item()):
                stats.nodes_skipped_low_entropy += 1
                continue
            unary_new[n] = (1.0 - lam) * unary_new[n] + lam * probs
            stats.nodes_injected += 1
            touched = True
        if not touched:
            # counted as applied query but no node updated
            pass

    if confidences:
        stats.mean_confidence = float(sum(confidences) / len(confidences))
    unary_new = unary_new / (unary_new.sum(dim=1, keepdim=True) + 1e-12)
    return unary_new, stats
