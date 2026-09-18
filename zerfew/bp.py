"""Training-free unary potentials and robust loopy belief propagation."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F


def init_beliefs_from_similarity(
    node_emb: torch.Tensor,
    class_emb: torch.Tensor,
    tau: float = 0.07,
) -> torch.Tensor:
    node_norm = F.normalize(node_emb, dim=-1)
    class_norm = F.normalize(class_emb, dim=-1)
    sim = node_norm @ class_norm.T
    return F.softmax(sim / tau, dim=-1)


def smooth_beliefs(beliefs: torch.Tensor, alpha: float = 0.25) -> torch.Tensor:
    num_classes = beliefs.size(1)
    return (1.0 - alpha) * beliefs + alpha * (1.0 / num_classes)


def build_edge_potential(
    num_classes: int,
    homophily: float,
    eps: float = 1e-6,
    gamma: float = 0.4,
    min_prob: float = 0.06,
    device=None,
) -> torch.Tensor:
    device = device or torch.device("cpu")
    same_w = float(homophily)
    diff_w = 1.0 - same_w
    psi = torch.full((num_classes, num_classes), diff_w, device=device)
    psi.fill_diagonal_(same_w)
    psi = gamma * psi + (1.0 - gamma) * (1.0 / num_classes)
    psi = torch.clamp(psi, min=min_prob)
    return psi / (psi.sum(dim=1, keepdim=True) + eps)


def build_reverse_edge_map(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    src, dst = edge_index
    key = (src * num_nodes + dst).detach().cpu().numpy()
    key_rev = (dst * num_nodes + src).detach().cpu().numpy()
    idx_map = {int(k): i for i, k in enumerate(key)}
    rev = np.array([idx_map.get(int(kr), -1) for kr in key_rev], dtype=np.int64)
    return torch.from_numpy(rev).to(edge_index.device)


def belief_propagation_robust(
    edge_index: torch.Tensor,
    unary: torch.Tensor,
    psi: torch.Tensor,
    iters: int = 20,
    damping: float = 0.70,
    eps: float = 1e-12,
    rev_edge: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    num_nodes, num_classes = unary.shape
    src, dst = edge_index
    num_edges = edge_index.size(1)
    if rev_edge is None:
        rev_edge = build_reverse_edge_map(edge_index, num_nodes)

    messages = torch.full((num_edges, num_classes), 1.0 / num_classes, device=unary.device)

    for _ in range(iters):
        incoming_log = torch.zeros((num_nodes, num_classes), device=unary.device)
        incoming_log.index_add_(0, dst, torch.log(messages + eps))
        prod_in = torch.exp(incoming_log)

        denom = torch.ones((num_edges, num_classes), device=unary.device)
        mask = rev_edge >= 0
        denom[mask] = messages[rev_edge[mask]]

        prod_excl = prod_in[src] / (denom + eps)
        msg_src = unary[src] * prod_excl
        msg_src = msg_src / (msg_src.sum(dim=1, keepdim=True) + eps)

        m_new = msg_src @ psi
        m_new = m_new / (m_new.sum(dim=1, keepdim=True) + eps)
        messages = (1.0 - damping) * messages + damping * m_new
        messages = messages / (messages.sum(dim=1, keepdim=True) + eps)

    incoming_log = torch.zeros((num_nodes, num_classes), device=unary.device)
    incoming_log.index_add_(0, dst, torch.log(messages + eps))
    beliefs = unary * torch.exp(incoming_log)
    return beliefs / (beliefs.sum(dim=1, keepdim=True) + eps)


def estimate_homophily_from_embeddings(
    edge_index: torch.Tensor,
    node_emb: torch.Tensor,
    num_random: int = 4000,
    seed: int = 42,
) -> float:
    """Map edge vs random cosine gap to a homophily prior in ~[0.55, 0.85].

    This replaces the notebook's unused LLM homophily stub. It does not call
    an LLM and does not use labels.
    """
    src, dst = edge_index
    mask = src < dst
    src_u, dst_u = src[mask], dst[mask]
    node_norm = F.normalize(node_emb, dim=-1)
    if src_u.numel() == 0:
        return 0.65
    sim_edge = (node_norm[src_u] * node_norm[dst_u]).sum(dim=-1).mean()
    rng = np.random.default_rng(seed)
    n = node_emb.size(0)
    k = min(int(num_random), n * 2)
    a = torch.from_numpy(rng.integers(0, n, size=k)).to(node_emb.device)
    b = torch.from_numpy(rng.integers(0, n, size=k)).to(node_emb.device)
    sim_rand = (node_norm[a] * node_norm[b]).sum(dim=-1).mean()
    delta = float((sim_edge - sim_rand).item())
    # squashed; typical Cora embedding homophily gives h around 0.6–0.75
    h = 0.55 + 0.30 * (1.0 / (1.0 + np.exp(-8.0 * delta)))
    return float(np.clip(h, 0.50, 0.90))
