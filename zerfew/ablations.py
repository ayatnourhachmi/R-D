"""Reproducible ablations for budgeted Stage 2 (offline mock by default)."""

from __future__ import annotations

import csv
import json
import os
from typing import List, Optional

import torch

from .data import TAGGraph
from .llm import DiagnosticOracleLLM, MockBundleLLM, build_llm
from .pipeline import encode_tag, run_stage1, run_stage2


def _row(
    method: str,
    lambda_val,
    acc: float,
    macro_f1: float,
    llm_calls: int,
    notes: str = "",
) -> dict:
    return {
        "method": method,
        "lambda": lambda_val if lambda_val is not None else "",
        "acc": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "llm_calls": int(llm_calls),
        "notes": notes,
    }


def run_ablations(
    graph: TAGGraph,
    results_dir: str = "results",
    st_model: str = "all-MiniLM-L6-v2",
    device: Optional[torch.device] = None,
    num_bundles: int = 10,
    bundle_size: int = 8,
    lambdas: Optional[List[float]] = None,
    seed: int = 42,
    encoder=None,
    cache_dir: str = "cache/ablations",
) -> List[dict]:
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)
    lambdas = lambdas or [0.05, 0.12, 0.25, 0.40]
    device = device or graph.edge_index.device

    node_emb, class_emb = encode_tag(
        graph, st_model=st_model, device=device, encoder=encoder
    )
    s1, unary, psi, rev, h = run_stage1(
        graph, node_emb, class_emb, seed=seed
    )
    rows = [
        _row(
            "BP-only (Stage 1)",
            None,
            s1.metrics["acc"],
            s1.metrics["macro_f1"],
            0,
            notes=f"h={h:.3f}; training-free; per-class F1={s1.metrics.get('per_class_f1')}",
        )
    ]

    live = build_llm(
        graph.class_names,
        mock_mode="noisy",
        node_emb=node_emb,
        class_emb=class_emb,
        node_texts=graph.node_texts,
        seed=seed,
    )
    backend_note = live.tag

    def stage2(
        strategy: str,
        lam: float,
        mock_mode: str,
        high_entropy_only: bool,
        tag: str,
        collapse_recovery: bool = True,
        llm_override=None,
    ):
        if llm_override is not None:
            llm = llm_override
        else:
            llm = MockBundleLLM(
                class_names=graph.class_names,
                mode=mock_mode,
                node_emb=node_emb,
                class_emb=class_emb,
                node_texts=graph.node_texts,
                seed=seed,
            ) if not live.is_live else live
        result = run_stage2(
            graph,
            unary=unary,
            beliefs_stage1=s1.beliefs,
            psi=psi,
            rev_edge=rev,
            node_emb=node_emb,
            class_emb=class_emb,
            bundle_strategy=strategy,
            num_bundles=num_bundles,
            bundle_size=bundle_size,
            bundle_strength=lam,
            mock_mode=mock_mode,
            cache_path=os.path.join(cache_dir, f"{tag}.jsonl"),
            seed=seed,
            llm=llm if (llm_override is not None or not live.is_live) else None,
            high_entropy_only=high_entropy_only,
            collapse_recovery=collapse_recovery,
        )
        return result

    # Core comparison at default λ
    default_lam = 0.12
    if live.is_live:
        print("[INFO] OPENROUTER_API_KEY set: core comparison uses the live model.")
        r_rand = stage2("random", default_lam, "noisy", True, "live_random")
        r_ent = stage2("entropy", default_lam, "noisy", True, "live_entropy")
        rows.append(
            _row(
                "BP + random bundles",
                default_lam,
                r_rand.metrics["acc"],
                r_rand.metrics["macro_f1"],
                r_rand.llm_calls,
                notes=f"live {backend_note}",
            )
        )
        rows.append(
            _row(
                "BP + entropy-targeted bundles",
                default_lam,
                r_ent.metrics["acc"],
                r_ent.metrics["macro_f1"],
                r_ent.llm_calls,
                notes=f"live {backend_note}; confidence-gated λ; high-entropy inject",
            )
        )
    else:
        r_rand = stage2("random", default_lam, "noisy", True, "mock_noisy_random")
        r_ent = stage2("entropy", default_lam, "noisy", True, "mock_noisy_entropy")
        rows.append(
            _row(
                "BP + random bundles",
                default_lam,
                r_rand.metrics["acc"],
                r_rand.metrics["macro_f1"],
                r_rand.llm_calls,
                notes="mock/noisy (free-tier analogue)",
            )
        )
        rows.append(
            _row(
                "BP + entropy-targeted bundles",
                default_lam,
                r_ent.metrics["acc"],
                r_ent.metrics["macro_f1"],
                r_ent.llm_calls,
                notes="mock/noisy; confidence-gated λ; high-entropy inject",
            )
        )

        # λ sweep on entropy-targeted + noisy mock
        for lam in lambdas:
            tag = f"sweep_lam_{lam:.2f}".replace(".", "p")
            r = stage2("entropy", lam, "noisy", True, tag)
            rows.append(
                _row(
                    "BP + entropy-targeted (λ sweep, mock/noisy)",
                    lam,
                    r.metrics["acc"],
                    r.metrics["macro_f1"],
                    r.llm_calls,
                    notes="same seeds/budget; vary λ",
                )
            )

        # stronger mock (semantic embeddings, still no labels)
        r_sem = stage2("entropy", default_lam, "semantic", True, "mock_semantic_entropy")
        rows.append(
            _row(
                "BP + entropy-targeted (mock/semantic)",
                default_lam,
                r_sem.metrics["acc"],
                r_sem.metrics["macro_f1"],
                r_sem.llm_calls,
                notes="stronger label-free mock; bundle-mean embedding vs class prompts",
            )
        )
        r_sem_rand = stage2("random", default_lam, "semantic", True, "mock_semantic_random")
        rows.append(
            _row(
                "BP + random bundles (mock/semantic)",
                default_lam,
                r_sem_rand.metrics["acc"],
                r_sem_rand.metrics["macro_f1"],
                r_sem_rand.llm_calls,
                notes="stronger mock, non-targeted seeds",
            )
        )

        # ungated injection control
        r_ungated = stage2("entropy", default_lam, "noisy", False, "ungated_entropy")
        rows.append(
            _row(
                "BP + entropy-targeted (no entropy inject gate)",
                default_lam,
                r_ungated.metrics["acc"],
                r_ungated.metrics["macro_f1"],
                r_ungated.llm_calls,
                notes="updates all bundle nodes; mock/noisy",
            )
        )

        r_no_rec = stage2(
            "entropy",
            default_lam,
            "noisy",
            True,
            "entropy_no_recovery",
            collapse_recovery=False,
        )
        rows.append(
            _row(
                "BP + entropy-targeted (no collapse recovery)",
                default_lam,
                r_no_rec.metrics["acc"],
                r_no_rec.metrics["macro_f1"],
                r_no_rec.llm_calls,
                notes="entropy×(1-max) + diversity only; mock/noisy",
            )
        )

        oracle = DiagnosticOracleLLM(graph.y, graph.num_classes)
        r_or_ent = stage2(
            "entropy",
            0.40,
            "noisy",
            True,
            "oracle_entropy",
            llm_override=oracle,
        )
        rows.append(
            _row(
                "BP + entropy-targeted (oracle diagnostic)",
                0.40,
                r_or_ent.metrics["acc"],
                r_or_ent.metrics["macro_f1"],
                r_or_ent.llm_calls,
                notes="USES LABELS; ceiling only; not a method result",
            )
        )
        r_or_rand = stage2(
            "random",
            0.40,
            "noisy",
            True,
            "oracle_random",
            llm_override=oracle,
        )
        rows.append(
            _row(
                "BP + random bundles (oracle diagnostic)",
                0.40,
                r_or_rand.metrics["acc"],
                r_or_rand.metrics["macro_f1"],
                r_or_rand.llm_calls,
                notes="USES LABELS; ceiling only; not a method result",
            )
        )

    csv_path = os.path.join(results_dir, "ablation_table.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["method", "lambda", "acc", "macro_f1", "llm_calls", "notes"]
        )
        writer.writeheader()
        writer.writerows(rows)

    with open(os.path.join(results_dir, "ablation_table.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "text_source": graph.text_source,
                "n_nodes": graph.num_nodes,
                "n_classes": graph.num_classes,
                "stage1_h_norm": s1.diagnostics.h_norm,
                "stage1_collapse": s1.diagnostics.collapse_ratio,
                "stage1_pred_counts": s1.diagnostics.pred_counts,
                "stage1_per_class_f1": s1.metrics.get("per_class_f1"),
                "class_names": graph.class_names,
                "rows": rows,
            },
            handle,
            indent=2,
        )
    print(f"[INFO] wrote {csv_path}")
    return rows
