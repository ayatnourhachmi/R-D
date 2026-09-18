from zerfew.llm import MockBundleLLM, query_bundle_distribution
from zerfew.utils import JsonlCache


def test_mock_is_deterministic(tmp_path):
    names = ["Theory", "Neural Networks", "Genetics"]
    texts = ["complexity of algorithms", "backpropagation in multilayer nets", "crossover mutation"]
    llm = MockBundleLLM(names, mode="noisy", seed=7)
    cache_a = JsonlCache(str(tmp_path / "a.jsonl"))
    cache_b = JsonlCache(str(tmp_path / "b.jsonl"))
    r1 = query_bundle_distribution(llm, [0, 1], texts, names, cache_a, n_samples=1)
    r2 = query_bundle_distribution(llm, [0, 1], texts, names, cache_b, n_samples=1)
    assert r1.probs is not None and r2.probs is not None
    assert r1.probs == r2.probs
    assert r1.reason == "ok"
