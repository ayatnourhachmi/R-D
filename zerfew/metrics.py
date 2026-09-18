"""Accuracy and macro-F1 with an sklearn-free fallback."""

from __future__ import annotations

from typing import Dict

import numpy as np

try:
    from sklearn.metrics import accuracy_score, f1_score

    _SKLEARN = True
except ImportError:
    _SKLEARN = False


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int | None = None) -> Dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if _SKLEARN:
        per = f1_score(y_true, y_pred, average=None, zero_division=0)
        return {
            "acc": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "per_class_f1": [float(x) for x in per],
        }
    acc = float((y_true == y_pred).mean()) if len(y_true) else 0.0
    c = int(num_classes or max(int(y_true.max(initial=0)), int(y_pred.max(initial=0))) + 1)
    f1s = []
    for k in range(c):
        tp = np.logical_and(y_true == k, y_pred == k).sum()
        fp = np.logical_and(y_true != k, y_pred == k).sum()
        fn = np.logical_and(y_true == k, y_pred != k).sum()
        prec = tp / (tp + fp + 1e-12)
        rec = tp / (tp + fn + 1e-12)
        f1s.append(2 * prec * rec / (prec + rec + 1e-12))
    return {"acc": acc, "macro_f1": float(np.mean(f1s) if f1s else 0.0), "per_class_f1": [float(x) for x in f1s]}


def print_stage_metrics(title: str, metrics: Dict[str, float], extra: dict | None = None) -> None:
    print(f"\n=== {title} ===")
    print(f"Accuracy : {metrics['acc']:.4f}")
    print(f"Macro-F1 : {metrics['macro_f1']:.4f}")
    if extra:
        for k, v in extra.items():
            print(f"{k}: {v}")
