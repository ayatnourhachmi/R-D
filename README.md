# ZerFew-GraphTransfer

Training-free zero/few-shot transfer of LLM semantics onto **text-attributed graphs** (TAGs).

**Authors:** Imane Zolati, Ayat Nour Hachmi (International University of Rabat).  
**Revision:** September 2026 — Stage 2 hardened under a ≤10-call LLM budget; label leakage and a leaked API key removed.

This is a research/portfolio codebase. It is **not** a SOTA claim. Stage 1 (sentence embeddings + loopy belief propagation) is the backbone. Stage 2 is **budgeted refinement**: at most ten bundle-level LLM queries, with entropy-targeted seeds and confidence-gated injection.

## What this repository does

1. **Stage 1 (0 LLM calls).** Embed node titles/abstracts and class prompts with `all-MiniLM-L6-v2`, build unary potentials, run damped loopy BP with a homophily pairwise prior.
2. **Stage 2 (≤10 LLM-equivalent calls).** If uncertainty remains (or when forced for ablations), query an LLM on small topology-aware **bundles** and mix the returned class distribution into high-entropy unaries, then re-run BP.
3. **No GNN training.** Few-shot clamping of labeled nodes is optional and unused in the reported table.

## Honest data note (label leakage fix)

Earlier versions wrote the evaluation class into each node string (`[Neural Networks]`, `Category hint: {y}`). That **invalidates** zero-shot numbers (including the old Acc ≈ 0.5587 table).

This revision uses **McCallum Cora titles and abstracts** (from the TAPE `cora_orig` release), aligned to the standard 2,708-node citation graph. Labels are used **only for evaluation**. A leakage assertion fails the loader if the old injection patterns reappear.

The compact cache is `data/cora_tag_compact.npz` (texts + graph + labels). It is small enough to live in git so demos run **offline**.

## Install

Python 3.10+ recommended. CPU is enough for Cora.

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`torch` extra index (CPU example):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

The first run downloads `all-MiniLM-L6-v2` (~90 MB) via Hugging Face. No OpenRouter key is required.

## Reproduce the results table (no paid key)

```bash
python main.py --ablations
```

On the bundled Cora titles/abstracts (seed 42, CPU, mock LLM) this currently reports:

- **Stage 1 (BP only):** Acc **0.6573**, macro-F1 **0.5989**, 0 LLM calls
- **Stage 2 (mock, 10 calls):** same Acc/F1 — budgeted refinement does not beat BP here
- **Oracle diagnostic (uses labels, not a method):** Acc 0.6606–0.6629

Those numbers are in `results/ablation_table.csv`. Do not compare them to the withdrawn ~0.56 table, which had leaked class names in the node text.

| path | contents |
|------|----------|
| `results/ablation_table.csv` | BP-only vs random bundles vs entropy-targeted; λ sweep; Acc, macro-F1, LLM calls |
| `results/ablation_table.json` | same rows plus diagnostics |
| `results/fig_*.png` | comparison / λ-sweep plots |

Default Stage 2 backend is a **deterministic mock LLM** (`mock/noisy`). It is a poorly calibrated free-tier analogue (hash-seeded, light lexical bias from the prompt). A stronger label-free mock (`--mock_mode semantic`) averages bundle embeddings against class prompts.

### Single pipeline run (prints Stage 1 and Stage 2 Acc / macro-F1)

```bash
python main.py
# or
python -m zerfew
```

### Optional live LLM (still ≤10 HTTP calls)

```bash
cp .env.example .env
# put the key in .env — never in notebooks or git
export OPENROUTER_API_KEY="..."   # or rely on python-dotenv loading .env
python main.py --self_consistency 2 --num_bundles 10
```

When a key is set, self-consistency defaults to 2 samples and the number of bundles is **capped** so `bundles × samples ≤ 10`. The key is read from **`OPENROUTER_API_KEY` only**. It is never printed.

If a key was ever committed to git history, **rotate it** on OpenRouter. Do not reuse an exposed key.

## Tests

```bash
pytest tests -q
```

Covers label-leakage guards, malformed LLM JSON rejection, entropy-targeted seeds, gated injection, and mock determinism.

## Project layout

```
zerfew/             # pipeline, BP, bundles, LLM, ablations
data/cora_tag_compact.npz
main.py             # CLI
main.ipynb          # short demo (no secrets)
notebooks/demo.py
report/             # revised write-up (Sept 2026)
results/            # tables and figures from --ablations
tests/
```

## Method sketch (Stage 2)

- **Seed ranking:** `score(i) = H(b_i) × (1 − max_c b_i(c))`, plus k-means cluster coverage and a minimum hop distance between seeds.
- **Injection:** `λ_eff = λ × confidence(LLM)`, applied only to nodes with high normalized entropy. Malformed class distributions are **rejected**.
- **Self-consistency:** 2–3 samples averaged when using OpenRouter; skipped for the mock.

If Stage 2 does not beat Stage 1 on this demo, that is reported as a negative/neutral result. Do not treat mock numbers as SOTA.

## Citation / data

Cora graph: Sen et al.; texts: McCallum et al., packaged for TAG work by TAPE (He et al., ICLR 2024). Related methods discussed in the report: LLM-BP, DENSE, LLM4NG, PKD.
