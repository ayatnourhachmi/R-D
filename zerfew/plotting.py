"""Figures for the ablation table."""

from __future__ import annotations

import os
from typing import List

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def plot_ablations(rows: List[dict], results_dir: str = "results") -> List[str]:
    os.makedirs(results_dir, exist_ok=True)
    paths = []

    # Main three-way comparison if present
    want = [
        "BP-only (Stage 1)",
        "BP + random bundles",
        "BP + entropy-targeted bundles",
    ]
    main = []
    for name in want:
        found = next((r for r in rows if r["method"] == name), None)
        if found:
            main.append(found)
    if len(main) >= 2:
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        x = np.arange(len(main))
        w = 0.35
        acc = [r["acc"] for r in main]
        f1 = [r["macro_f1"] for r in main]
        ax.bar(x - w / 2, acc, w, label="Accuracy", color="#3C5488")
        ax.bar(x + w / 2, f1, w, label="Macro-F1", color="#E64B35")
        ax.set_xticks(x)
        ax.set_xticklabels([r["method"].replace("BP + ", "BP+\n") for r in main], fontsize=8)
        ax.set_ylabel("Score")
        ax.set_ylim(0.0, max(0.75, max(acc + f1) + 0.08))
        ax.legend(frameon=False)
        ax.set_title("Stage 1 vs budgeted Stage 2 (≤10 LLM-equivalent calls)")
        fig.tight_layout()
        p = os.path.join(results_dir, "fig_stage_comparison.png")
        fig.savefig(p, dpi=160)
        plt.close(fig)
        paths.append(p)

    sweep = [r for r in rows if "λ sweep" in r["method"] or "lambda sweep" in r["method"].lower()]
    if sweep:
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        lams = [float(r["lambda"]) for r in sweep]
        acc = [r["acc"] for r in sweep]
        f1 = [r["macro_f1"] for r in sweep]
        ax.plot(lams, acc, marker="o", label="Accuracy", color="#3C5488")
        ax.plot(lams, f1, marker="s", label="Macro-F1", color="#E64B35")
        bp = next((r for r in rows if r["method"].startswith("BP-only")), None)
        if bp:
            ax.axhline(bp["acc"], color="#3C5488", ls="--", lw=1, alpha=0.7, label="BP acc")
            ax.axhline(bp["macro_f1"], color="#E64B35", ls="--", lw=1, alpha=0.7, label="BP F1")
        ax.set_xlabel("λ (bundle mix, before confidence gating)")
        ax.set_ylabel("Score")
        ax.set_title("λ sweep on entropy-targeted bundles (mock/noisy)")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        p = os.path.join(results_dir, "fig_lambda_sweep.png")
        fig.savefig(p, dpi=160)
        plt.close(fig)
        paths.append(p)

    # Full method chart
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    labels = [r["method"][:42] for r in rows]
    acc = [r["acc"] for r in rows]
    y = np.arange(len(rows))
    ax.barh(y, acc, color="#4DBBD5")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Accuracy")
    ax.set_title("All reported runs (honest; mock LLM unless a key is set)")
    fig.tight_layout()
    p = os.path.join(results_dir, "fig_all_runs_acc.png")
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(p)
    return paths
