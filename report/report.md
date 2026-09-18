# ZerFew-GraphTransfer

**Adaptive Zero/Few-Shot Transfer of Large Language Models to Text-Attributed Graphs**

Imane Zolati and Ayat Nour Hachmi  
International University of Rabat (UIR), ESIN — Rabat, Morocco  
**Revised September 2026**

## Abstract

ZerFew-GraphTransfer is a **training-free** pipeline for node classification on text-attributed graphs: sentence-embedding unary potentials, loopy belief propagation (Stage 1), and at most **ten** topology-aware LLM bundle queries (Stage 2). This revision treats Stage 2 as **budgeted refinement under API constraints**, not as an unconstrained accuracy booster.

Two validity bugs in the original demo are fixed: evaluation labels were written into node text, and an OpenRouter key was hardcoded in a notebook. With McCallum Cora titles/abstracts (labels held out of $X$), Stage 1 reaches **Acc 0.6573 / macro-F1 0.5989** (0 LLM calls). A mock free-tier LLM does **not** improve that. A label-using oracle with the same 10-call budget gains only about 0.3–0.6 accuracy points. We do not claim SOTA.

## What changed in this revision

- **Label leakage removed.** No `[true_class]` or `Category hint: {y}` in node text. The old Acc ≈ 0.5587 table is withdrawn.
- **Secrets.** `OPENROUTER_API_KEY` from the environment only; never printed. Rotate any key that appeared on `main`.
- **Stage 2 harden.** Seeds ranked by entropy × (1 − max belief), plus cluster/hop diversity and optional collapse-recovery seeds. λ gated by LLM confidence. High-entropy (or unary/BP-conflict) injection only. Malformed class distributions rejected.
- **Offline ablations.** `python main.py --ablations` writes `results/ablation_table.csv` without a paid key.

## Method (short)

Unary: MiniLM cosine to class prompts, smoothed. Pairwise: homophily $h$ estimated from embeddings (not an LLM stub). BP: damped loopy messages.

Stage 2 prompt asks for a length-$C$ distribution. Mock LLM if no key; optional 2–3 self-consistency samples on OpenRouter with `bundles × samples ≤ 10`.

## Results (offline, seed 42)

| Method | λ | Acc | Macro-F1 | LLM calls |
|--------|---|-----|----------|-----------|
| Zero-shot BP (Stage 1) | — | **0.6573** | **0.5989** | 0 |
| BP + random bundles (mock/noisy) | 0.12 | 0.6573 | 0.5989 | 10 |
| BP + entropy-targeted (mock/noisy) | 0.12 | 0.6573 | 0.5989 | 10 |
| BP + entropy-targeted (mock/semantic) | 0.12 | 0.6573 | 0.5989 | 10 |
| BP + entropy-targeted (oracle, diagnostic) | 0.40 | 0.6606 | 0.6028 | 10 |
| BP + random bundles (oracle, diagnostic) | 0.40 | 0.6629 | 0.6036 | 10 |

Oracle rows **use gold labels** and are a ceiling, not a method.

Stage 1 per-class F1: Case Based 0.627, Genetic Algorithms 0.829, Neural Networks 0.797, Probabilistic Methods 0.822, Reinforcement Learning 0.808, Rule Learning 0.304, **Theory 0.006**. Theory is collapsed into Rule Learning. $H_{\mathrm{norm}}=0.385$ would **not** trigger Stage 2 at $\tau_1=0.55$.

λ sweep on the noisy mock is flat: confidence gating rejects or down-weights almost all mass.

## Failure analysis

1. The previous ~0.56 figure was contaminated by leaked labels. Real-text Stage 1 is stronger, so Stage 2 has less headroom.
2. Ten bundles inject on the order of 16–25 nodes on a 2,708-node graph. Even an oracle barely moves Acc.
3. Entropy targeting misses **confidently wrong** Theory nodes. Random oracle slightly beat entropy oracle here.
4. A semantic mock that reuses MiniLM is unconfident exactly where BP is uncertain, so the gate injects nothing — correct behaviour, not a bug in the gate.

Stage 2 would need more calls, a calibrated LLM with information beyond MiniLM, and targeting of confident disagreements. Until then it is budgeted engineering, not a metric win.

## Reproduce

```bash
pip install -r requirements.txt
pytest tests -q
python main.py --ablations
```

No OpenRouter key required. See the repository README.

## Authorship

Authors are unchanged: Imane Zolati, Ayat Nour Hachmi.
