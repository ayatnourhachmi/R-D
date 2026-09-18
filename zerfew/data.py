"""Label-free Cora text-attributed graph loader.

Node texts are titles/abstracts from the McCallum Cora extractions (via the
TAPE release). Labels are used only for evaluation — they are never written
into the text used for unary potentials.

The previous demo concatenated ``[true_class]`` / ``Category hint: {y}`` into
node text; that leakage is treated as a hard error.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_COMPACT_PATH = os.path.join(REPO_ROOT, "data", "cora_tag_compact.npz")

CORA_CLASS_NAMES = [
    "Case Based",
    "Genetic Algorithms",
    "Neural Networks",
    "Probabilistic Methods",
    "Reinforcement Learning",
    "Rule Learning",
    "Theory",
]

_HINT_RE = re.compile(r"category\s*hint\s*:\s*\d+", re.I)


class LabelLeakageError(RuntimeError):
    """Raised when evaluation labels appear to be injected into node text."""


@dataclass
class TAGGraph:
    edge_index: torch.Tensor
    y: torch.Tensor
    node_texts: List[str]
    class_names: List[str]
    num_nodes: int
    num_classes: int
    text_source: str
    citeids: Optional[List[str]] = None

    def to(self, device) -> "TAGGraph":
        self.edge_index = self.edge_index.to(device)
        self.y = self.y.to(device)
        return self


def _forbidden_injection(text: str, class_name: str, label_id: int) -> Optional[str]:
    if f"[{class_name}]" in text:
        return "bracketed class name"
    compact = class_name.replace(" ", "_")
    if f"[{compact}]" in text:
        return "bracketed class name"
    if _HINT_RE.search(text):
        return "category hint with label id"
    if re.search(rf"\btrue[_ ]class\b", text, re.I):
        return "true_class marker"
    stripped = text.strip()
    if stripped == class_name or stripped == compact:
        return "text equals class name"
    if stripped == str(int(label_id)):
        return "text equals label id"
    return None


def assert_texts_label_free(
    texts: Sequence[str],
    labels: Sequence[int],
    class_names: Sequence[str],
) -> None:
    """Fail if texts use the old explicit leakage patterns.

    Natural mentions of topic words inside a real title/abstract are allowed
    (a paper about neural nets may contain those words). Injecting the
    evaluation label as a feature is not.
    """
    if len(texts) != len(labels):
        raise LabelLeakageError("text/label length mismatch")
    n_own_name = 0
    for i, text in enumerate(texts):
        if not isinstance(text, str):
            raise LabelLeakageError(f"node {i} text is not a string")
        y_i = int(labels[i])
        if y_i < 0 or y_i >= len(class_names):
            raise LabelLeakageError(f"node {i} has invalid label {y_i}")
        reason = _forbidden_injection(text, class_names[y_i], y_i)
        if reason:
            raise LabelLeakageError(f"node {i}: {reason}")
        if class_names[y_i].lower() in text.lower():
            n_own_name += 1
    # The old leak put the class name in *every* node. Flag that collapse.
    if len(texts) >= 20 and n_own_name == len(texts):
        raise LabelLeakageError(
            "every node text contains its class name; likely label injection"
        )


def load_cora_tag(
    compact_path: str = DEFAULT_COMPACT_PATH,
    device: Optional[torch.device] = None,
    check_leakage: bool = True,
) -> TAGGraph:
    if not os.path.exists(compact_path):
        raise FileNotFoundError(
            f"Cora TAG cache not found at {compact_path}. "
            "This file should be tracked in data/cora_tag_compact.npz "
            "(titles/abstracts only; no labels in text)."
        )
    packed = np.load(compact_path, allow_pickle=True)
    y = packed["y"].astype(np.int64)
    edge_index_np = packed["edge_index"].astype(np.int64)
    texts = [str(t) for t in packed["texts"].tolist()]
    class_names = [str(c).replace("_", " ") for c in packed["class_names"].tolist()]
    citeids = packed["citeids"].astype(str).tolist() if "citeids" in packed.files else None

    if check_leakage:
        assert_texts_label_free(texts, y, class_names)

    device = device or torch.device("cpu")
    graph = TAGGraph(
        edge_index=torch.from_numpy(edge_index_np).long().to(device),
        y=torch.from_numpy(y).long().to(device),
        node_texts=texts,
        class_names=class_names,
        num_nodes=int(len(texts)),
        num_classes=int(len(class_names)),
        text_source=(
            "McCallum Cora title+abstract (TAPE cora_orig extractions); "
            "labels held out of text features"
        ),
        citeids=citeids,
    )
    return graph
