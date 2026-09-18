"""Bundle seed sampling: random topology vs entropy-targeted with diversity."""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import torch


def adjacency_list(edge_index: torch.Tensor, num_nodes: int) -> List[List[int]]:
    src, dst = edge_index.detach().cpu().numpy()
    adj: List[List[int]] = [[] for _ in range(num_nodes)]
    for u, v in zip(src.tolist(), dst.tolist()):
        if u == v:
            continue
        adj[int(u)].append(int(v))
    for i in range(num_nodes):
        # unique neighbors, stable
        seen = set()
        uniq = []
        for v in adj[i]:
            if v not in seen:
                seen.add(v)
                uniq.append(v)
        adj[i] = uniq
    return adj


def _seed_too_close(
    adj: Sequence[Sequence[int]],
    seeds: Sequence[int],
    node: int,
    min_hops: int,
) -> bool:
    if not seeds or min_hops <= 0:
        return False
    seed_set = set(int(s) for s in seeds)
    if node in seed_set:
        return True
    seen = {node}
    frontier = [node]
    dist = 0
    while frontier and dist < min_hops:
        nxt = []
        for u in frontier:
            for v in adj[u]:
                if v in seen:
                    continue
                if v in seed_set:
                    return True
                seen.add(v)
                nxt.append(v)
        frontier = nxt
        dist += 1
    return False


def _cluster_labels(node_emb: torch.Tensor, k: int, seed: int) -> np.ndarray:
    from sklearn.cluster import KMeans

    x = node_emb.detach().cpu().numpy()
    k = max(1, min(k, x.shape[0]))
    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    return km.fit_predict(x)


def sample_bundles_random(
    edge_index: torch.Tensor,
    num_nodes: int,
    num_bundles: int = 10,
    bundle_size: int = 8,
    seed: int = 42,
) -> List[List[int]]:
    rng = np.random.default_rng(seed)
    adj = adjacency_list(edge_index, num_nodes)
    bundles: List[List[int]] = []
    attempts = 0
    used_cores = set()
    while len(bundles) < num_bundles and attempts < num_bundles * 50:
        attempts += 1
        core = int(rng.integers(0, num_nodes))
        if core in used_cores:
            continue
        neigh = adj[core]
        if not neigh:
            continue
        k = min(bundle_size - 1, len(neigh))
        extra = rng.choice(neigh, size=k, replace=False).tolist()
        bundles.append([core] + [int(x) for x in extra])
        used_cores.add(core)
    return bundles[:num_bundles]


def starved_class_ids(pred: np.ndarray, num_classes: int, frac: float = 0.5) -> List[int]:
    counts = np.bincount(pred, minlength=num_classes)
    expected = max(len(pred) / float(num_classes), 1.0)
    return [int(c) for c in range(num_classes) if counts[c] < frac * expected]


def sample_bundles_entropy_targeted(
    edge_index: torch.Tensor,
    scores: torch.Tensor,
    num_bundles: int = 10,
    bundle_size: int = 8,
    min_hops: int = 2,
    node_emb: Optional[torch.Tensor] = None,
    seed: int = 42,
    unary: Optional[torch.Tensor] = None,
    pred: Optional[np.ndarray] = None,
    collapse_recovery: bool = True,
) -> List[List[int]]:
    """Pick seeds by entropy×(1−max belief) with cluster + hop diversity.

    If Stage 1 has starved classes (near-zero predicted mass), also seed
    nodes whose *unary* still prefers those classes. Entropy targeting
    alone misses confidently wrong collapsed regions.
    """
    num_nodes = int(scores.numel())
    adj = adjacency_list(edge_index, num_nodes)
    score_np = scores.detach().cpu().numpy().astype(np.float64)
    order = np.argsort(-score_np)

    seeds: List[int] = []
    if (
        collapse_recovery
        and unary is not None
        and pred is not None
        and num_bundles >= 2
    ):
        num_classes = int(unary.size(1))
        starved = starved_class_ids(np.asarray(pred), num_classes)
        unary_np = unary.detach().cpu().numpy()
        n_recover = min(len(starved), max(1, num_bundles // 3))
        for cls in starved[:n_recover]:
            # prefer nodes BP did not already assign to cls
            bonus = (np.asarray(pred) != cls).astype(np.float64)
            rank = unary_np[:, cls] + 0.15 * bonus
            for cand in np.argsort(-rank):
                cand = int(cand)
                if _seed_too_close(adj, seeds, cand, min_hops):
                    continue
                seeds.append(cand)
                break

    if node_emb is not None and num_bundles > 1:
        n_clusters = int(min(max(num_bundles, 2), 8, num_nodes))
        labels = _cluster_labels(node_emb, n_clusters, seed)
        # best node per cluster (among reasonably uncertain nodes)
        for c in range(n_clusters):
            members = np.where(labels == c)[0]
            if members.size == 0:
                continue
            best = int(members[np.argmax(score_np[members])])
            if _seed_too_close(adj, seeds, best, min_hops):
                # try next-best in cluster
                ranked = members[np.argsort(-score_np[members])]
                picked = None
                for cand in ranked:
                    cand = int(cand)
                    if not _seed_too_close(adj, seeds, cand, min_hops):
                        picked = cand
                        break
                if picked is None:
                    continue
                best = picked
            seeds.append(best)
            if len(seeds) >= num_bundles:
                break

    for node in order:
        node = int(node)
        if len(seeds) >= num_bundles:
            break
        if _seed_too_close(adj, seeds, node, min_hops):
            continue
        seeds.append(node)

    # fallback: ignore hop constraint
    if len(seeds) < num_bundles:
        for node in order:
            node = int(node)
            if node not in seeds:
                seeds.append(node)
            if len(seeds) >= num_bundles:
                break

    bundles: List[List[int]] = []
    used = set()
    for core in seeds[:num_bundles]:
        neigh = adj[core]
        neigh_sorted = sorted(neigh, key=lambda v: -score_np[v])
        extra = []
        for v in neigh_sorted:
            if v == core:
                continue
            extra.append(int(v))
            if len(extra) >= bundle_size - 1:
                break
        bundle = [int(core)] + extra
        bundles.append(bundle)
        used.update(bundle)
    return bundles
