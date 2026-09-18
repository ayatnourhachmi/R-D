"""CLI: python -m zerfew  |  python main.py"""

from __future__ import annotations

import argparse
import json
import os

import torch

from .ablations import run_ablations
from .data import load_cora_tag
from .llm import api_key_is_set, resolve_api_key
from .pipeline import run_zerfew
from .plotting import plot_ablations
from .utils import seed_everything


def _device(name: str) -> torch.device:
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="ZerFew-GraphTransfer: training-free TAG inference (Stage 1 BP + budgeted Stage 2)"
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--st_model", default="all-MiniLM-L6-v2")
    p.add_argument("--tau_sim", type=float, default=0.07)
    p.add_argument("--smooth_alpha", type=float, default=0.25)
    p.add_argument("--homophily", type=float, default=-1.0, help="-1 = estimate from embeddings")
    p.add_argument("--bp_iters", type=int, default=20)
    p.add_argument("--bp_damping", type=float, default=0.70)
    p.add_argument("--tau1", type=float, default=0.55)
    p.add_argument("--num_bundles", type=int, default=10)
    p.add_argument("--bundle_size", type=int, default=8)
    p.add_argument("--bundle_strength", type=float, default=0.12)
    p.add_argument("--bundle_strategy", choices=["entropy", "random"], default="entropy")
    p.add_argument("--entropy_gate", type=float, default=0.40)
    p.add_argument("--inject_all_bundle_nodes", action="store_true")
    p.add_argument("--mock_mode", choices=["noisy", "semantic"], default="noisy")
    p.add_argument("--self_consistency", type=int, default=0, help="0 = auto (2 if API key, else 1)")
    p.add_argument("--max_llm_calls", type=int, default=10)
    p.add_argument("--cache_path", default="cache/bundles.jsonl")
    p.add_argument("--openrouter_model", default="")
    p.add_argument("--force_stage2", action="store_true", default=True)
    p.add_argument("--skip_stage2_if_confident", action="store_true")
    p.add_argument("--ablations", action="store_true")
    p.add_argument("--results_dir", default="results")
    return p


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    seed_everything(args.seed)
    device = _device(args.device)
    print(f"[INFO] device={device} torch={torch.__version__}")
    print("[INFO] OPENROUTER_API_KEY set" if api_key_is_set() else "[INFO] no OPENROUTER_API_KEY; using deterministic mock LLM")
    # Touch resolve so .env is loaded, but never print the secret.
    _ = resolve_api_key()

    graph = load_cora_tag(device=device)
    print(
        f"[INFO] Cora TAG N={graph.num_nodes} E={graph.edge_index.size(1) // 2} "
        f"C={graph.num_classes}"
    )
    print(f"[INFO] sample text: {graph.node_texts[0][:160]!r}...")

    n_samples = args.self_consistency
    if n_samples <= 0:
        n_samples = 2 if api_key_is_set() else 1
    homophily = None if args.homophily < 0 else args.homophily
    force = not args.skip_stage2_if_confident

    if args.ablations:
        rows = run_ablations(
            graph,
            results_dir=args.results_dir,
            st_model=args.st_model,
            device=device,
            num_bundles=args.num_bundles,
            bundle_size=args.bundle_size,
            seed=args.seed,
        )
        figs = plot_ablations(rows, results_dir=args.results_dir)
        print("[INFO] figures:", figs)
        print("\n=== ABLATION TABLE ===")
        print(f"{'method':48s} {'λ':6s} {'acc':7s} {'macro-F1':8s} {'calls':5s}")
        for r in rows:
            lam = f"{r['lambda']}" if r["lambda"] != "" else "-"
            print(f"{r['method'][:48]:48s} {lam:6s} {r['acc']:.4f}  {r['macro_f1']:.4f}   {r['llm_calls']:5d}")
        return

    if args.openrouter_model:
        os.environ.setdefault("OPENROUTER_MODEL", args.openrouter_model)

    out = run_zerfew(
        graph,
        st_model=args.st_model,
        device=device,
        tau_sim=args.tau_sim,
        smooth_alpha=args.smooth_alpha,
        homophily=homophily,
        bp_iters=args.bp_iters,
        bp_damping=args.bp_damping,
        tau1=args.tau1,
        bundle_strategy=args.bundle_strategy,
        num_bundles=args.num_bundles,
        bundle_size=args.bundle_size,
        bundle_strength=args.bundle_strength,
        entropy_gate=args.entropy_gate,
        high_entropy_only=not args.inject_all_bundle_nodes,
        mock_mode=args.mock_mode,
        n_samples=n_samples,
        max_llm_calls=args.max_llm_calls,
        cache_path=args.cache_path,
        seed=args.seed,
        force_stage2=force,
    )
    summary = {
        name: {
            "acc": r.metrics["acc"],
            "macro_f1": r.metrics["macro_f1"],
            "llm_calls": r.llm_calls,
            "h_norm": r.diagnostics.h_norm,
            "collapse": r.diagnostics.collapse_ratio,
        }
        for name, r in out.items()
    }
    os.makedirs(args.results_dir, exist_ok=True)
    path = os.path.join(args.results_dir, "last_run.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"[INFO] wrote {path}")


if __name__ == "__main__":
    main()
