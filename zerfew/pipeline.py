"""End-to-end training-free pipeline: Stage 1 BP, Stage 2 budgeted bundles."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np
import torch

from .bp import (
    belief_propagation_robust,
    build_edge_potential,
    build_reverse_edge_map,
    estimate_homophily_from_embeddings,
    init_beliefs_from_similarity,
    smooth_beliefs,
)
from .bundles import sample_bundles_entropy_targeted, sample_bundles_random
from .data import TAGGraph
from .diagnostics import Diagnostics, compute_diagnostics, uncertainty_score
from .injection import InjectionStats, apply_bundle_constraints
from .llm import BundleLLM, build_llm
from .metrics import evaluate, print_stage_metrics


@dataclass
class StageResult:
    name: str
    pred: np.ndarray
    beliefs: torch.Tensor
    metrics: Dict[str, float]
    diagnostics: Diagnostics
    llm_calls: int
    extra: Dict[str, Any] = field(default_factory=dict)


def encode_tag(
    graph: TAGGraph,
    st_model: str = "all-MiniLM-L6-v2",
    device: Optional[torch.device] = None,
    encoder=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = device or graph.edge_index.device
    if encoder is None:
        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer(st_model, device=str(device))
    node_emb = encoder.encode(
        graph.node_texts,
        show_progress_bar=True,
        convert_to_tensor=True,
        normalize_embeddings=True,
    ).to(device)
    class_prompts = [
        f"A scientific paper about {name.lower()}." for name in graph.class_names
    ]
    class_emb = encoder.encode(
        class_prompts,
        show_progress_bar=False,
        convert_to_tensor=True,
        normalize_embeddings=True,
    ).to(device)
    return node_emb, class_emb


def run_stage1(
    graph: TAGGraph,
    node_emb: torch.Tensor,
    class_emb: torch.Tensor,
    tau_sim: float = 0.07,
    smooth_alpha: float = 0.25,
    homophily: Optional[float] = None,
    bp_iters: int = 20,
    bp_damping: float = 0.70,
    tau1: float = 0.55,
    seed: int = 42,
) -> tuple[StageResult, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    device = graph.edge_index.device
    unary0 = init_beliefs_from_similarity(node_emb, class_emb, tau=tau_sim)
    unary = smooth_beliefs(unary0, alpha=smooth_alpha)
    if homophily is None:
        homophily = estimate_homophily_from_embeddings(
            graph.edge_index, node_emb, seed=seed
        )
        print(f"[INFO] embedding-based homophily prior h={homophily:.3f}")
    psi = build_edge_potential(graph.num_classes, homophily, device=device)
    rev = build_reverse_edge_map(graph.edge_index, graph.num_nodes)
    beliefs = belief_propagation_robust(
        graph.edge_index, unary, psi, iters=bp_iters, damping=bp_damping, rev_edge=rev
    )
    pred = beliefs.argmax(dim=-1).detach().cpu().numpy()
    y = graph.y.detach().cpu().numpy()
    metrics = evaluate(y, pred, num_classes=graph.num_classes)
    diag = compute_diagnostics(beliefs, tau1=tau1)
    result = StageResult(
        name="stage1_bp",
        pred=pred,
        beliefs=beliefs,
        metrics=metrics,
        diagnostics=diag,
        llm_calls=0,
        extra={"homophily": homophily},
    )
    print_stage_metrics(
        "STAGE 1: Zero-shot BP (0 LLM calls)",
        metrics,
        extra={
            "LLM calls": 0,
            "H_norm": f"{diag.h_norm:.4f}",
            "collapse": f"{diag.collapse_ratio:.4f}",
            "pred_dist": diag.pred_counts,
            "per_class_f1": [round(x, 3) for x in metrics.get("per_class_f1", [])],
            "stage2_would_trigger": diag.trigger_stage2,
        },
    )
    return result, unary, psi, rev, float(homophily)


def run_stage2(
    graph: TAGGraph,
    unary: torch.Tensor,
    beliefs_stage1: torch.Tensor,
    psi: torch.Tensor,
    rev_edge: torch.Tensor,
    node_emb: torch.Tensor,
    class_emb: torch.Tensor,
    bundle_strategy: str = "entropy",
    num_bundles: int = 10,
    bundle_size: int = 8,
    bundle_strength: float = 0.12,
    bp_iters: int = 20,
    bp_damping: float = 0.70,
    tau1: float = 0.55,
    entropy_gate: float = 0.40,
    high_entropy_only: bool = True,
    mock_mode: str = "noisy",
    n_samples: int = 1,
    max_llm_calls: int = 10,
    cache_path: str = "cache/bundles.jsonl",
    seed: int = 42,
    llm: Optional[BundleLLM] = None,
    min_hops: int = 2,
    collapse_recovery: bool = True,
) -> StageResult:
    if bundle_strategy not in {"random", "entropy"}:
        raise ValueError(f"unknown bundle strategy: {bundle_strategy}")

    n_samples = max(1, int(n_samples))
    if llm is None:
        llm = build_llm(
            graph.class_names,
            mock_mode=mock_mode,
            node_emb=node_emb,
            class_emb=class_emb,
            node_texts=graph.node_texts,
            seed=seed,
        )
    if llm.is_live:
        max_bundles = max(1, max_llm_calls // n_samples)
        if num_bundles * n_samples > max_llm_calls:
            print(
                f"[INFO] capping bundles {num_bundles} → {max_bundles} so that "
                f"{n_samples} samples stay within {max_llm_calls} LLM calls"
            )
            num_bundles = max_bundles
    else:
        # mock: samples are free; still report planned call count as bundle count
        pass

    scores = uncertainty_score(beliefs_stage1)
    pred_s1 = beliefs_stage1.argmax(dim=-1).detach().cpu().numpy()
    conflict = (unary.argmax(dim=-1) != beliefs_stage1.argmax(dim=-1)) & (
        unary.max(dim=-1).values > 0.30
    )
    if bundle_strategy == "random":
        bundles = sample_bundles_random(
            graph.edge_index,
            graph.num_nodes,
            num_bundles=num_bundles,
            bundle_size=bundle_size,
            seed=seed,
        )
        extra_mask = None
    else:
        bundles = sample_bundles_entropy_targeted(
            graph.edge_index,
            scores,
            num_bundles=num_bundles,
            bundle_size=bundle_size,
            min_hops=min_hops,
            node_emb=node_emb,
            seed=seed,
            unary=unary,
            pred=pred_s1,
            collapse_recovery=collapse_recovery,
        )
        extra_mask = conflict if collapse_recovery else None
    print(
        f"[INFO] Stage 2 bundles={len(bundles)} strategy={bundle_strategy} "
        f"llm={llm.tag} samples={n_samples} λ={bundle_strength} "
        f"entropy_gate={entropy_gate}"
    )

    unary_new, stats = apply_bundle_constraints(
        unary=unary,
        beliefs_for_gate=beliefs_stage1,
        bundles=bundles,
        node_texts=graph.node_texts,
        class_names=graph.class_names,
        llm=llm,
        cache_path=cache_path,
        strength=bundle_strength,
        n_samples=n_samples,
        entropy_gate=entropy_gate,
        high_entropy_only=high_entropy_only,
        extra_inject_mask=extra_mask,
    )
    if not llm.is_live:
        # Count mock bundle queries as the comparable "call" budget used in tables.
        stats.llm_http_calls = stats.bundles_queried * n_samples

    beliefs = belief_propagation_robust(
        graph.edge_index,
        unary_new,
        psi,
        iters=bp_iters,
        damping=bp_damping,
        rev_edge=rev_edge,
    )
    pred = beliefs.argmax(dim=-1).detach().cpu().numpy()
    y = graph.y.detach().cpu().numpy()
    metrics = evaluate(y, pred, num_classes=graph.num_classes)
    diag = compute_diagnostics(beliefs, tau1=tau1)
    result = StageResult(
        name=f"stage2_{bundle_strategy}_{llm.tag}",
        pred=pred,
        beliefs=beliefs,
        metrics=metrics,
        diagnostics=diag,
        llm_calls=int(stats.llm_http_calls),
        extra={"injection": stats.as_dict(), "num_bundles": len(bundles)},
    )
    print_stage_metrics(
        "STAGE 2: Budgeted LLM bundle refinement",
        metrics,
        extra={
            "LLM calls": stats.llm_http_calls,
            "H_norm": f"{diag.h_norm:.4f}",
            "collapse": f"{diag.collapse_ratio:.4f}",
            "pred_dist": diag.pred_counts,
            "bundles_applied": stats.bundles_applied,
            "bundles_rejected": stats.bundles_rejected,
            "nodes_injected": stats.nodes_injected,
            "nodes_skipped_low_entropy": stats.nodes_skipped_low_entropy,
            "mean_llm_confidence": f"{stats.mean_confidence:.3f}",
        },
    )
    return result


def run_zerfew(
    graph: TAGGraph,
    st_model: str = "all-MiniLM-L6-v2",
    device: Optional[torch.device] = None,
    tau_sim: float = 0.07,
    smooth_alpha: float = 0.25,
    homophily: Optional[float] = None,
    bp_iters: int = 20,
    bp_damping: float = 0.70,
    tau1: float = 0.55,
    bundle_strategy: str = "entropy",
    num_bundles: int = 10,
    bundle_size: int = 8,
    bundle_strength: float = 0.12,
    entropy_gate: float = 0.40,
    high_entropy_only: bool = True,
    mock_mode: str = "noisy",
    n_samples: int = 1,
    max_llm_calls: int = 10,
    cache_path: str = "cache/bundles.jsonl",
    seed: int = 42,
    encoder=None,
    force_stage2: bool = True,
    collapse_recovery: bool = True,
) -> Dict[str, StageResult]:
    device = device or graph.edge_index.device
    print(f"[INFO] encoding {graph.num_nodes} nodes with {st_model}")
    print(f"[INFO] text source: {graph.text_source}")
    node_emb, class_emb = encode_tag(
        graph, st_model=st_model, device=device, encoder=encoder
    )
    s1, unary, psi, rev, h = run_stage1(
        graph,
        node_emb,
        class_emb,
        tau_sim=tau_sim,
        smooth_alpha=smooth_alpha,
        homophily=homophily,
        bp_iters=bp_iters,
        bp_damping=bp_damping,
        tau1=tau1,
        seed=seed,
    )
    out = {"stage1": s1}
    if force_stage2 or s1.diagnostics.trigger_stage2:
        s2 = run_stage2(
            graph,
            unary=unary,
            beliefs_stage1=s1.beliefs,
            psi=psi,
            rev_edge=rev,
            node_emb=node_emb,
            class_emb=class_emb,
            bundle_strategy=bundle_strategy,
            num_bundles=num_bundles,
            bundle_size=bundle_size,
            bundle_strength=bundle_strength,
            bp_iters=bp_iters,
            bp_damping=bp_damping,
            tau1=tau1,
            entropy_gate=entropy_gate,
            high_entropy_only=high_entropy_only,
            mock_mode=mock_mode,
            n_samples=n_samples,
            max_llm_calls=max_llm_calls,
            cache_path=cache_path,
            seed=seed,
            collapse_recovery=collapse_recovery,
        )
        out["stage2"] = s2
        delta = s2.metrics["acc"] - s1.metrics["acc"]
        print(
            f"\n[INFO] Stage2 − Stage1 accuracy: {delta:+.4f} "
            f"(honest; no claim that Stage 2 must win under a mock/free LLM)"
        )
    else:
        print("[INFO] diagnostics below tau1; Stage 2 skipped (pass --force_stage2 to run).")
    return out
