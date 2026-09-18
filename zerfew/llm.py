"""LLM backends: deterministic mock (offline) and optional OpenRouter.

Self-consistency (2–3 samples) is used only when OPENROUTER_API_KEY is set,
and total HTTP calls stay within ``max_llm_calls`` (default 10).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .utils import JsonlCache, extract_json_object, hash_key, seed_from_key


def resolve_api_key() -> str:
    """Read the key from the environment only. Never print it."""
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    return os.environ.get("OPENROUTER_API_KEY", "").strip()


def api_key_is_set() -> bool:
    return bool(resolve_api_key())


def make_bundle_prompt(bundle_texts: Sequence[str], class_names: Sequence[str]) -> str:
    classes = [{"id": i, "name": n} for i, n in enumerate(class_names)]
    joined = "\n\n---\n\n".join(
        f"[Node {i + 1}]\n{t}" for i, t in enumerate(bundle_texts)
    )
    import json

    return f"""Classify this bundle of academic papers. Output ONLY JSON.

{{"label_id": int(0-{len(class_names) - 1}), "probs": [{len(class_names)} floats summing to 1]}}

Rules:
- probs must have length {len(class_names)}, be non-negative, and sum to 1.
- Do not be overconfident. If the bundle is mixed or unclear, spread probability.
- No probability should exceed 0.85 unless the evidence is overwhelming.

Classes: {json.dumps(classes, ensure_ascii=False)}

Texts:
{joined}
""".strip()


def validate_class_distribution(
    obj: Any,
    num_classes: int,
) -> Tuple[Optional[np.ndarray], Optional[int], str]:
    """Return (probs, label_id, reason). probs is None iff the output is rejected."""
    if not isinstance(obj, dict):
        return None, None, "not_object"
    probs_raw = obj.get("probs", None)
    label_id = obj.get("label_id", None)
    if label_id is not None:
        try:
            label_id = int(label_id)
        except (TypeError, ValueError):
            return None, None, "label_id_not_int"
        if label_id < 0 or label_id >= num_classes:
            return None, None, "label_id_oob"

    if probs_raw is None:
        return None, label_id, "missing_probs"
    if not isinstance(probs_raw, (list, tuple)):
        return None, label_id, "probs_not_list"
    if len(probs_raw) != num_classes:
        return None, label_id, "wrong_length"
    try:
        arr = np.array(probs_raw, dtype=np.float64)
    except (TypeError, ValueError):
        return None, label_id, "non_numeric"
    if arr.ndim != 1 or arr.size != num_classes:
        return None, label_id, "bad_shape"
    if not np.isfinite(arr).all():
        return None, label_id, "non_finite"
    if np.any(arr < -1e-8):
        return None, label_id, "negative"
    total = float(arr.sum())
    if total <= 1e-8:
        return None, label_id, "zero_sum"
    arr = arr / total
    if label_id is None:
        label_id = int(arr.argmax())
    return arr, label_id, "ok"


def distribution_confidence(probs: np.ndarray) -> float:
    """Confidence in [0, 1]: (1 - normalized entropy) × max probability."""
    c = len(probs)
    log_c = np.log(c)
    ent = -np.sum(probs * np.log(probs + 1e-12))
    h_norm = float(ent / log_c) if log_c > 0 else 1.0
    return float(np.clip((1.0 - h_norm) * float(probs.max()), 0.0, 1.0))


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / max(temperature, 1e-6)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


@dataclass
class LLMResult:
    probs: Optional[List[float]]
    label_id: Optional[int]
    confidence: float
    reason: str
    n_samples: int
    n_valid: int
    backend: str
    raw_preview: str = ""


class BundleLLM:
    def complete(self, prompt: str, sample_index: int = 0) -> str:
        raise NotImplementedError

    @property
    def tag(self) -> str:
        raise NotImplementedError

    @property
    def is_live(self) -> bool:
        return False


class MockBundleLLM(BundleLLM):
    """Deterministic offline stand-in. Does not use labels.

    * noisy — hash-seeded, weakly calibrated (free-tier analogue)
    * semantic — mean bundle embedding vs class prompts (stronger, still
      training-free and label-free)
    """

    def __init__(
        self,
        class_names: Sequence[str],
        mode: str = "noisy",
        node_emb: Optional[torch.Tensor] = None,
        class_emb: Optional[torch.Tensor] = None,
        node_texts: Optional[Sequence[str]] = None,
        seed: int = 42,
    ):
        if mode not in {"noisy", "semantic"}:
            raise ValueError(f"unknown mock mode: {mode}")
        self.class_names = list(class_names)
        self.mode = mode
        self.node_emb = node_emb
        self.class_emb = class_emb
        self.node_texts = list(node_texts) if node_texts is not None else None
        self.seed = seed
        self._last_nodes: List[int] = []

    @property
    def tag(self) -> str:
        return f"mock/{self.mode}"

    def bind_bundle_nodes(self, nodes: Sequence[int]) -> None:
        self._last_nodes = [int(n) for n in nodes]

    def complete(self, prompt: str, sample_index: int = 0) -> str:
        import json

        c = len(self.class_names)
        key = f"{self.seed}|{self.mode}|{prompt}|{sample_index}|{self._last_nodes}"
        rng = np.random.default_rng(seed_from_key(key))

        if self.mode == "semantic" and self.node_emb is not None and self.class_emb is not None:
            nodes = self._last_nodes or [0]
            vec = self.node_emb[nodes].mean(dim=0, keepdim=True)
            vec = F.normalize(vec, dim=-1)
            cls = F.normalize(self.class_emb, dim=-1)
            logits = (vec @ cls.T).squeeze(0).detach().cpu().numpy()
            # mild deterministic jitter so it is not identical to Stage-1 unary
            logits = logits + 0.05 * rng.normal(size=c)
            probs = _softmax(logits, temperature=0.35)
        else:
            logits = rng.normal(0.0, 1.0, size=c)
            blob = prompt.lower()
            for i, name in enumerate(self.class_names):
                hits = 0
                for tok in name.lower().split():
                    if len(tok) > 3 and tok in blob:
                        hits += 1
                logits[i] += 0.45 * hits
            probs = _softmax(logits, temperature=1.15)

        label_id = int(probs.argmax())
        payload = {"label_id": label_id, "probs": [float(x) for x in probs]}
        return json.dumps(payload)


@dataclass
class OpenRouterCfg:
    api_key: str
    model: str = "allenai/molmo-2-8b:free"
    base_url: str = "https://openrouter.ai/api/v1/chat/completions"
    max_tokens: int = 256
    timeout: int = 60
    temperature: float = 0.0
    max_retries: int = 4


class OpenRouterLLM(BundleLLM):
    def __init__(self, cfg: OpenRouterCfg):
        if not cfg.api_key:
            raise ValueError("OpenRouterLLM requires a non-empty API key")
        self.cfg = cfg

    @property
    def tag(self) -> str:
        return f"openrouter/{self.cfg.model}"

    @property
    def is_live(self) -> bool:
        return True

    def complete(self, prompt: str, sample_index: int = 0) -> str:
        import requests

        temperature = self.cfg.temperature if sample_index == 0 else max(self.cfg.temperature, 0.4)
        headers = {
            "Authorization": f"Bearer {self.cfg.api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.cfg.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": self.cfg.max_tokens,
        }
        last_err = "unknown"
        for attempt in range(self.cfg.max_retries):
            try:
                resp = requests.post(
                    self.cfg.base_url,
                    headers=headers,
                    json=body,
                    timeout=self.cfg.timeout,
                )
                if resp.status_code == 429:
                    time.sleep(2 ** attempt)
                    last_err = "rate_limited"
                    continue
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"]
            except Exception as exc:  # noqa: BLE001 — network variability
                last_err = type(exc).__name__
                if attempt == self.cfg.max_retries - 1:
                    return f'{{"error": "{last_err}"}}'
                time.sleep(2 ** attempt)
        return '{"error":"max_retries"}'


def query_bundle_distribution(
    llm: BundleLLM,
    bundle_nodes: Sequence[int],
    node_texts: Sequence[str],
    class_names: Sequence[str],
    cache: JsonlCache,
    n_samples: int = 1,
    max_nodes_in_prompt: int = 6,
) -> LLMResult:
    nodes = [int(n) for n in bundle_nodes[:max_nodes_in_prompt]]
    texts = [str(node_texts[n])[:700] for n in nodes]
    prompt = make_bundle_prompt(texts, class_names)
    cache_key = hash_key(
        {
            "nodes": nodes,
            "model": llm.tag,
            "n_samples": n_samples,
            "num_classes": len(class_names),
        }
    )
    cached = cache.get(cache_key)
    if cached is not None:
        return LLMResult(
            probs=cached.get("probs"),
            label_id=cached.get("label_id"),
            confidence=float(cached.get("confidence", 0.0)),
            reason=cached.get("reason", "cache"),
            n_samples=int(cached.get("n_samples", n_samples)),
            n_valid=int(cached.get("n_valid", 0)),
            backend=llm.tag,
            raw_preview="cached",
        )

    if hasattr(llm, "bind_bundle_nodes"):
        llm.bind_bundle_nodes(nodes)

    valid: List[np.ndarray] = []
    last_reason = "no_sample"
    raw_preview = ""
    for s in range(max(1, n_samples)):
        raw = llm.complete(prompt, sample_index=s)
        if s == 0:
            raw_preview = str(raw)[:240]
        obj = extract_json_object(raw)
        probs, label_id, reason = validate_class_distribution(obj, len(class_names))
        last_reason = reason
        if probs is not None:
            valid.append(probs)

    if not valid:
        result = LLMResult(
            probs=None,
            label_id=None,
            confidence=0.0,
            reason=f"rejected:{last_reason}",
            n_samples=n_samples,
            n_valid=0,
            backend=llm.tag,
            raw_preview=raw_preview,
        )
        cache.set(
            cache_key,
            {
                "probs": None,
                "label_id": None,
                "confidence": 0.0,
                "reason": result.reason,
                "n_samples": n_samples,
                "n_valid": 0,
            },
        )
        return result

    mean = np.mean(np.stack(valid, axis=0), axis=0)
    mean = mean / mean.sum()
    agreement = 1.0
    if len(valid) > 1:
        dots = []
        for a in valid:
            dots.append(float(np.dot(a, mean) / (np.linalg.norm(a) * np.linalg.norm(mean) + 1e-12)))
        agreement = float(np.mean(dots))
    conf = distribution_confidence(mean) * agreement
    result = LLMResult(
        probs=mean.tolist(),
        label_id=int(mean.argmax()),
        confidence=float(conf),
        reason="ok",
        n_samples=n_samples,
        n_valid=len(valid),
        backend=llm.tag,
        raw_preview=raw_preview,
    )
    cache.set(
        cache_key,
        {
            "probs": result.probs,
            "label_id": result.label_id,
            "confidence": result.confidence,
            "reason": result.reason,
            "n_samples": n_samples,
            "n_valid": result.n_valid,
        },
    )
    return result


class DiagnosticOracleLLM(BundleLLM):
    """Majority-label bundle oracle. Uses y — diagnostic ceiling only, not a method."""

    def __init__(self, y: torch.Tensor | np.ndarray, num_classes: int):
        if hasattr(y, "detach"):
            y = y.detach().cpu().numpy()
        self.y = np.asarray(y)
        self.num_classes = int(num_classes)
        self._last_nodes: List[int] = []

    @property
    def tag(self) -> str:
        return "diagnostic/oracle"

    def bind_bundle_nodes(self, nodes: Sequence[int]) -> None:
        self._last_nodes = [int(n) for n in nodes]

    def complete(self, prompt: str, sample_index: int = 0) -> str:
        import json
        from collections import Counter

        nodes = self._last_nodes or [0]
        votes = [int(self.y[n]) for n in nodes if 0 <= n < len(self.y)]
        if not votes:
            votes = [0]
        maj, _ = Counter(votes).most_common(1)[0]
        peak = 0.80
        probs = np.full(self.num_classes, (1.0 - peak) / max(self.num_classes - 1, 1))
        probs[maj] = peak
        return json.dumps({"label_id": int(maj), "probs": [float(x) for x in probs]})


def build_llm(
    class_names: Sequence[str],
    mock_mode: str = "noisy",
    node_emb: Optional[torch.Tensor] = None,
    class_emb: Optional[torch.Tensor] = None,
    node_texts: Optional[Sequence[str]] = None,
    seed: int = 42,
    model: Optional[str] = None,
) -> BundleLLM:
    key = resolve_api_key()
    if key:
        model = model or os.environ.get("OPENROUTER_MODEL", "allenai/molmo-2-8b:free")
        return OpenRouterLLM(OpenRouterCfg(api_key=key, model=model))
    return MockBundleLLM(
        class_names=class_names,
        mode=mock_mode,
        node_emb=node_emb,
        class_emb=class_emb,
        node_texts=node_texts,
        seed=seed,
    )
