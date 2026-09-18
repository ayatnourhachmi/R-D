import torch

from zerfew.bundles import sample_bundles_entropy_targeted, sample_bundles_random
from zerfew.diagnostics import uncertainty_score
from zerfew.injection import apply_bundle_constraints
from zerfew.llm import MockBundleLLM


def _toy_graph(n=40, c=3, seed=0):
    torch.manual_seed(seed)
    # path-like + a few extra edges
    src = list(range(n - 1)) + list(range(1, n))
    dst = list(range(1, n)) + list(range(n - 1))
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    # make a cluster of high-entropy nodes at the start
    beliefs = torch.softmax(torch.randn(n, c), dim=-1)
    beliefs[0:8] = torch.ones(8, c) / c
    beliefs[20:28] = torch.softmax(10 * torch.eye(c)[0].repeat(8, 1), dim=-1)
    return edge_index, beliefs


def test_entropy_seeds_prefer_uncertain_nodes():
    edge_index, beliefs = _toy_graph()
    scores = uncertainty_score(beliefs)
    bundles = sample_bundles_entropy_targeted(
        edge_index, scores, num_bundles=4, bundle_size=4, min_hops=2, node_emb=None, seed=0
    )
    seeds = [b[0] for b in bundles]
    # at least one seed from the high-entropy prefix
    assert any(s < 12 for s in seeds)
    assert len(bundles) == 4


def test_random_bundle_count_and_size():
    edge_index, _ = _toy_graph()
    bundles = sample_bundles_random(edge_index, 40, num_bundles=5, bundle_size=4, seed=1)
    assert len(bundles) == 5
    assert all(1 <= len(b) <= 4 for b in bundles)


def test_injection_skips_low_entropy_and_malformed():
    edge_index, beliefs = _toy_graph()
    n, c = beliefs.shape
    unary = beliefs.clone()
    texts = [f"paper {i} about graphs and kernels" for i in range(n)]
    names = ["Theory", "Networks", "Genetics"]
    llm = MockBundleLLM(names, mode="noisy", seed=0)

    class BadLLM(MockBundleLLM):
        def complete(self, prompt, sample_index=0):
            return "this is not a distribution"

    unary_new, stats = apply_bundle_constraints(
        unary=unary,
        beliefs_for_gate=beliefs,
        bundles=[[0, 1, 2], [22, 23, 24]],
        node_texts=texts,
        class_names=names,
        llm=BadLLM(names, mode="noisy", seed=0),
        cache_path="cache/test_bad.jsonl",
        strength=0.5,
        high_entropy_only=True,
        entropy_gate=0.4,
    )
    assert stats.bundles_rejected == 2
    assert torch.allclose(unary_new, unary)

    unary_new, stats = apply_bundle_constraints(
        unary=unary,
        beliefs_for_gate=beliefs,
        bundles=[[0, 1, 2], [22, 23, 24]],
        node_texts=texts,
        class_names=names,
        llm=llm,
        cache_path="cache/test_ok.jsonl",
        strength=0.8,
        high_entropy_only=True,
        entropy_gate=0.35,
    )
    # high-entropy prefix should be eligible; confident cluster 22-24 may be skipped
    assert stats.nodes_skipped_low_entropy >= 1 or stats.nodes_injected >= 1
