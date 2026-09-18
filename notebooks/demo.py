# ZerFew-GraphTransfer demo (no secrets, no label leakage)
# Run all cells top to bottom. Stage 2 uses a mock LLM unless OPENROUTER_API_KEY is set.

import os
from zerfew.data import load_cora_tag
from zerfew.llm import api_key_is_set
from zerfew.pipeline import run_zerfew
from zerfew.utils import seed_everything
import torch

seed_everything(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)
print("API key set:" , api_key_is_set())  # boolean only — never print the key

graph = load_cora_tag(device=device)
print(graph.num_nodes, graph.num_classes, graph.text_source)
print("sample text:", graph.node_texts[0][:240])

out = run_zerfew(
    graph,
    device=device,
    bundle_strategy="entropy",
    num_bundles=10,
    bundle_strength=0.12,
    mock_mode="noisy",
    force_stage2=True,
)

print("Stage 1 Acc/F1", out["stage1"].metrics)
print("Stage 2 Acc/F1", out["stage2"].metrics)
print("Stage 2 LLM calls", out["stage2"].llm_calls)
