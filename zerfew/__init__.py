"""ZerFew-GraphTransfer: training-free zero/few-shot inference on TAGs."""

__version__ = "0.2.0"

from .data import LabelLeakageError, TAGGraph, load_cora_tag
from .pipeline import StageResult, run_stage1, run_stage2, run_zerfew

__all__ = [
    "LabelLeakageError",
    "TAGGraph",
    "load_cora_tag",
    "StageResult",
    "run_stage1",
    "run_stage2",
    "run_zerfew",
    "__version__",
]
