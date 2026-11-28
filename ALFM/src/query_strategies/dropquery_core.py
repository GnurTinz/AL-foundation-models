"""DropQuery MC-mean probability inference, shortlist, and K-means diversity selection.

Implements Sec. 3 (DropQuery + MC mean softmax probability) and Sec. 7
(optional cost-aware DropQuery selection) without requiring torch at import time.
"""

from __future__ import annotations

import hashlib
from typing import Any
from typing import Dict
from typing import List
from typing import Optional
from typing import Sequence
from typing import Tuple
from typing import Union

import numpy as np
from numpy.typing import NDArray

from ALFM.src.evaluation.cost_metrics import SampleID
from ALFM.src.query.csq import cost_aware_acquisition_score
from ALFM.src.query.csq import estimate_expected_cost


def derive_seed(base_seed: int, *tags: Any) -> int:
    """Deterministically derive an isolated 32-bit integer seed from base_seed and tags."""
    payload = "|".join([str(base_seed)] + [str(t) for t in tags]).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little") % (2**31 - 1)


def _softmax_numpy(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def predict_dropquery_mean_numpy(
    weights: NDArray[np.floating[Any]],
    bias: NDArray[np.floating[Any]],
    z: NDArray[np.floating[Any]],
    M: int = 3,
    rho: float = 0.75,
    rng: Optional[np.random.Generator] = None,
    chunk_size: int = 4096,
) -> Tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute DropQuery disagreement count, MC mean probability, and clean probability.

    Uses inverted Bernoulli feature dropout: z^(m) = (z * b^(m)) / (1 - rho).
    `p_mean` is the mean of the M dropout softmax probability vectors ONLY
    (does NOT include clean probability p0).
    Processes embeddings in chunks so [M, N, C] is never materialized.
    """
    if M < 1 or not (0.0 <= rho < 1.0):
        raise ValueError(f"require M >= 1 and 0 <= rho < 1, got M={M}, rho={rho}")
    z_arr = np.asarray(z, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)  # [C, d]
    b_arr = np.asarray(bias, dtype=np.float64)  # [C]
    if z_arr.ndim != 2 or w_arr.ndim != 2 or b_arr.ndim != 1:
        raise ValueError("invalid tensor shapes for linear head prediction")
    n, d = z_arr.shape
    num_classes, w_d = w_arr.shape
    if d != w_d or b_arr.shape != (num_classes,):
        raise ValueError(
            f"dimension mismatch: z={z_arr.shape}, W={w_arr.shape}, b={b_arr.shape}"
        )

    if rng is None:
        rng = np.random.default_rng()

    count = np.zeros(n, dtype=np.int64)
    p_mean = np.zeros((n, num_classes), dtype=np.float64)
    p0 = np.zeros((n, num_classes), dtype=np.float64)
    keep_prob = 1.0 - float(rho)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        z_chunk = z_arr[start:end]
        p0_chunk = _softmax_numpy(z_chunk @ w_arr.T + b_arr)
        y0_chunk = np.argmax(p0_chunk, axis=-1)
        p0[start:end] = p0_chunk

        chunk_count = np.zeros(end - start, dtype=np.int64)
        chunk_p_mean = np.zeros((end - start, num_classes), dtype=np.float64)
        for _ in range(M):
            if rho > 0.0:
                mask = (rng.random(z_chunk.shape) >= rho).astype(np.float64)
                z_drop = (z_chunk * mask) / keep_prob
            else:
                z_drop = z_chunk
            pm = _softmax_numpy(z_drop @ w_arr.T + b_arr)
            chunk_count += (np.argmax(pm, axis=-1) != y0_chunk).astype(np.int64)
            chunk_p_mean += pm / float(M)

        count[start:end] = chunk_count
        p_mean[start:end] = chunk_p_mean

    return count, p_mean, p0


def predict_dropquery_mean_torch(
    head: Any,
    z: Any,
    M: int = 3,
    rho: float = 0.75,
    chunk_size: int = 4096,
    seed: Optional[int] = None,
) -> Tuple[Any, Any, Any]:
    """PyTorch reference kernel matching Sec. 3.3 with chunked streaming.

    Puts `head` in `eval()` mode so any internal dropout is disabled, then
    applies inverted Bernoulli feature dropout externally M times.
    """
    import torch
    import torch.nn.functional as F

    if M < 1 or not (0.0 <= rho < 1.0):
        raise ValueError(f"require M >= 1 and 0 <= rho < 1, got M={M}, rho={rho}")

    head.eval()
    device = z.device
    gen = None
    if seed is not None:
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))

    n = int(z.shape[0])
    counts: List[Any] = []
    p_means: List[Any] = []
    p0s: List[Any] = []
    keep_prob = 1.0 - float(rho)

    with torch.no_grad():
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            zc = z[start:end]
            p0c = head(zc).float().softmax(dim=-1)
            y0c = p0c.argmax(dim=-1)
            cnt = torch.zeros_like(y0c)
            pm_acc = torch.zeros_like(p0c)
            for _ in range(M):
                if rho > 0.0:
                    if gen is not None:
                        keep = (
                            torch.rand(zc.shape, device=device, generator=gen) >= rho
                        ).to(zc.dtype)
                        z_drop = (zc * keep) / keep_prob
                    else:
                        z_drop = F.dropout(zc, p=rho, training=True)
                else:
                    z_drop = zc
                pm = head(z_drop).float().softmax(dim=-1)
                cnt += (pm.argmax(dim=-1) != y0c).long()
                pm_acc += pm / float(M)
            counts.append(cnt)
            p_means.append(pm_acc)
            p0s.append(p0c)

    if n == 0:
        num_classes = int(head(z[:0]).shape[-1])
        return (
            torch.empty((0,), dtype=torch.long, device=device),
            torch.empty((0, num_classes), dtype=torch.float32, device=device),
            torch.empty((0, num_classes), dtype=torch.float32, device=device),
        )
    return torch.cat(counts, dim=0), torch.cat(p_means, dim=0), torch.cat(p0s, dim=0)


def _numpy_kmeans(
    x: NDArray[np.float32],
    k: int,
    seed: int = 0,
    n_init: int = 10,
    max_iter: int = 50,
) -> Tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    """Deterministic pure-NumPy K-means++ fallback when FAISS is unavailable."""
    x64 = np.asarray(x, dtype=np.float64)
    n, d = x64.shape
    rng = np.random.default_rng(seed)

    best_inertia = float("inf")
    best_labels = np.zeros(n, dtype=np.int64)
    best_centroids = np.zeros((k, d), dtype=np.float64)
    best_sq_dists = np.zeros(n, dtype=np.float64)

    for _ in range(max(1, n_init)):
        # K-means++ initialization
        centroids = np.empty((k, d), dtype=np.float64)
        first = int(rng.integers(0, n))
        centroids[0] = x64[first]
        min_sq = np.sum((x64 - centroids[0]) ** 2, axis=1)
        for c_idx in range(1, k):
            total = float(min_sq.sum())
            if total <= 1e-15:
                nxt = int(rng.integers(0, n))
            else:
                probs = min_sq / total
                nxt = int(rng.choice(n, p=probs))
            centroids[c_idx] = x64[nxt]
            new_sq = np.sum((x64 - centroids[c_idx]) ** 2, axis=1)
            min_sq = np.minimum(min_sq, new_sq)

        labels = np.zeros(n, dtype=np.int64)
        for _it in range(max_iter):
            # Squared Euclidean distances [n, k]
            dists = (
                np.sum(x64**2, axis=1, keepdims=True)
                + np.sum(centroids**2, axis=1, keepdims=True).T
                - 2.0 * (x64 @ centroids.T)
            )
            np.maximum(dists, 0.0, out=dists)
            new_labels = np.argmin(dists, axis=1).astype(np.int64)
            if np.array_equal(new_labels, labels) and _it > 0:
                break
            labels = new_labels
            for c_idx in range(k):
                members = x64[labels == c_idx]
                if len(members) > 0:
                    centroids[c_idx] = members.mean(axis=0)

        sq_dists = np.sum((x64 - centroids[labels]) ** 2, axis=1)
        inertia = float(sq_dists.sum())
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
            best_centroids = centroids.copy()
            best_sq_dists = sq_dists.copy()

    return best_labels, best_centroids, best_sq_dists


def run_kmeans_embeddings(
    embeddings: NDArray[np.floating[Any]],
    k: int,
    seed: int = 0,
    n_init: int = 10,
    backend: str = "auto",
) -> Tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64], str]:
    """Cluster raw embeddings into k clusters and return (cluster_ids, centroids, sq_dists, backend_used).

    Handles edge case k >= n cleanly without calling K-means.
    Prefers deterministic FAISS CPU when backend='auto' (or FAISS GPU if explicitly requested).
    """
    x = np.ascontiguousarray(embeddings, dtype=np.float32)
    n, d = x.shape
    if k <= 0 or n == 0:
        raise ValueError(f"invalid clustering inputs: n={n}, k={k}")
    if k >= n:
        return (
            np.arange(n, dtype=np.int64),
            x.astype(np.float64),
            np.zeros(n, dtype=np.float64),
            "exact_identity",
        )

    use_faiss = backend in ("auto", "faiss_cpu", "faiss_gpu")
    if use_faiss:
        try:
            import faiss

            use_gpu = backend == "faiss_gpu"
            km = faiss.Kmeans(
                d,
                int(k),
                niter=25,
                nredo=max(1, int(n_init)),
                seed=int(seed),
                gpu=1 if use_gpu else False,
                verbose=False,
                min_points_per_centroid=1,
                max_points_per_centroid=max(512, n),
            )
            km.train(x)
            sq_dists, cluster_idx = km.index.search(x, 1)
            return (
                cluster_idx.reshape(-1).astype(np.int64),
                km.centroids.astype(np.float64),
                np.maximum(sq_dists.reshape(-1).astype(np.float64), 0.0),
                "faiss_gpu" if use_gpu else "faiss_cpu",
            )
        except Exception:
            if backend in ("faiss_cpu", "faiss_gpu"):
                raise

    labels, centroids, sq_dists = _numpy_kmeans(
        x, k=int(k), seed=int(seed), n_init=max(1, int(n_init))
    )
    return labels, centroids, sq_dists, "numpy"


def centroid_init_select(
    embeddings: NDArray[np.floating[Any]],
    pool_ids: Sequence[SampleID],
    budget_init: int,
    seed: int = 0,
    kmeans_n_init: int = 10,
    backend: str = "auto",
) -> List[SampleID]:
    """Select initial labeled pool by K-means centroid nearest neighbors (Sec. 3.1)."""
    n = len(pool_ids)
    b0 = min(int(budget_init), n)
    if b0 <= 0:
        return []
    if b0 == n:
        return list(pool_ids)

    cluster_ids, _centroids, sq_dists, _used = run_kmeans_embeddings(
        embeddings, k=b0, seed=seed, n_init=kmeans_n_init, backend=backend
    )
    chosen_rows: List[int] = []
    chosen_set = set()
    for c_idx in range(b0):
        members = np.flatnonzero(cluster_ids == c_idx)
        if len(members) == 0:
            continue
        # Deterministic tie-break: smallest distance, then smallest pool_id
        order = sorted(
            members.tolist(),
            key=lambda r: (float(sq_dists[r]), str(pool_ids[r])),
        )
        pick = order[0]
        if pick not in chosen_set:
            chosen_rows.append(pick)
            chosen_set.add(pick)

    if len(chosen_rows) < b0:
        rng = np.random.default_rng(derive_seed(seed, "centroid_init_fill"))
        remaining = [r for r in range(n) if r not in chosen_set]
        perm = rng.permutation(len(remaining))
        for p_idx in perm[: b0 - len(chosen_rows)]:
            r = remaining[int(p_idx)]
            chosen_rows.append(r)
            chosen_set.add(r)

    return [pool_ids[r] for r in chosen_rows]


def _build_shortlist_rows(
    disagreement_counts: NDArray[np.int64],
    budget: int,
    mc_passes: int,
    shortlist_min_disagreement: Optional[int],
    seed: int,
) -> Tuple[NDArray[np.int64], int]:
    """Build DropQuery disagreement shortlist rows per Sec. 3.4."""
    n = len(disagreement_counts)
    b = min(int(budget), n)
    min_disagree = (
        int(shortlist_min_disagreement)
        if shortlist_min_disagreement is not None
        else (int(mc_passes) // 2 + 1)
    )

    shortlist = np.flatnonzero(disagreement_counts >= min_disagree)
    raw_shortlist_size = int(len(shortlist))

    if len(shortlist) < b:
        in_shortlist = np.zeros(n, dtype=np.bool_)
        in_shortlist[shortlist] = True
        remaining = np.flatnonzero(~in_shortlist)
        rng = np.random.default_rng(derive_seed(seed, "shortlist_tiebreak"))
        tie_noise = rng.random(len(remaining))
        # Sort remaining by descending disagreement count, seeded random tie-break
        order = np.lexsort((tie_noise, -disagreement_counts[remaining]))
        needed = b - len(shortlist)
        supplement = remaining[order[:needed]]
        shortlist = np.concatenate([shortlist, supplement])

    return shortlist.astype(np.int64), raw_shortlist_size


def select_dropquery_batch(
    pool_ids: Sequence[SampleID],
    embeddings: NDArray[np.floating[Any]],
    disagreement_counts: NDArray[np.int64],
    budget: int,
    *,
    mc_passes: int = 3,
    shortlist_min_disagreement: Optional[int] = None,
    seed: int = 0,
    kmeans_n_init: int = 10,
    backend: str = "auto",
) -> Tuple[List[SampleID], int]:
    """Select exactly min(budget, len(pool_ids)) unique global IDs via DropQuery (Sec. 3.4)."""
    n = len(pool_ids)
    b = min(int(budget), n)
    if b <= 0:
        return [], 0

    counts = np.asarray(disagreement_counts, dtype=np.int64)
    if counts.shape != (n,):
        raise ValueError(f"disagreement_counts shape {counts.shape} != ({n},)")
    if embeddings.shape[0] != n:
        raise ValueError(f"embeddings rows {embeddings.shape[0]} != {n}")

    shortlist_rows, raw_shortlist_size = _build_shortlist_rows(
        counts,
        budget=b,
        mc_passes=mc_passes,
        shortlist_min_disagreement=shortlist_min_disagreement,
        seed=seed,
    )

    if len(shortlist_rows) == b:
        selected_ids = [pool_ids[int(r)] for r in shortlist_rows]
        return selected_ids, raw_shortlist_size

    # K-means on ORIGINAL embeddings of shortlist (Sec. 3.4)
    shortlist_embs = embeddings[shortlist_rows]
    cluster_ids, _centroids, sq_dists, _used = run_kmeans_embeddings(
        shortlist_embs, k=b, seed=seed, n_init=kmeans_n_init, backend=backend
    )

    chosen_local: List[int] = []
    chosen_local_set = set()
    for c_idx in range(b):
        members = np.flatnonzero(cluster_ids == c_idx)
        if len(members) == 0:
            continue
        order = sorted(
            members.tolist(),
            key=lambda m: (float(sq_dists[m]), str(pool_ids[int(shortlist_rows[m])])),
        )
        pick = order[0]
        if pick not in chosen_local_set:
            chosen_local.append(pick)
            chosen_local_set.add(pick)

    if len(chosen_local) < b:
        rng = np.random.default_rng(derive_seed(seed, "empty_cluster_fill"))
        unselected_local = [
            m for m in range(len(shortlist_rows)) if m not in chosen_local_set
        ]
        tie_noise = rng.random(len(unselected_local))
        unselected_counts = counts[shortlist_rows[unselected_local]]
        order = np.lexsort((tie_noise, -unselected_counts))
        for idx in order[: b - len(chosen_local)]:
            m = unselected_local[int(idx)]
            chosen_local.append(m)
            chosen_local_set.add(m)

    selected_ids = [pool_ids[int(shortlist_rows[m])] for m in chosen_local]
    assert len(selected_ids) == b and len(set(selected_ids)) == b
    return selected_ids, raw_shortlist_size


def select_dropquery_cost_batch(
    pool_ids: Sequence[SampleID],
    embeddings: NDArray[np.floating[Any]],
    disagreement_counts: NDArray[np.int64],
    p_mean: NDArray[np.float64],
    budget: int,
    *,
    q_prev: float,
    alpha_prev: float,
    mc_passes: int = 3,
    shortlist_min_disagreement: Optional[int] = None,
    beta: float = 0.3,
    top_k_per_cluster: int = 5,
    seed: int = 0,
    kmeans_n_init: int = 10,
    backend: str = "auto",
) -> Tuple[List[SampleID], int, Dict[SampleID, float]]:
    """Optional cost-aware DropQuery variant `dropquery_cost+csq_mean` (Sec. 7).

    Keeps identical shortlist and K-means on original embeddings, then inside each
    cluster selects the highest a_i = (1 + u_i)^beta / c_hat_i among the top
    min(5, cluster_size) points nearest the centroid (tie-break: distance, then ID).
    """
    n = len(pool_ids)
    b = min(int(budget), n)
    if b <= 0:
        return [], 0, {}

    counts = np.asarray(disagreement_counts, dtype=np.int64)
    u = counts.astype(np.float64) / float(mc_passes)
    est_cost = estimate_expected_cost(p_mean, q_prev=q_prev, alpha_prev=alpha_prev)
    acq_score = cost_aware_acquisition_score(u, est_cost, beta=beta)
    est_lookup = {pool_ids[i]: float(est_cost[i]) for i in range(n)}

    shortlist_rows, raw_shortlist_size = _build_shortlist_rows(
        counts,
        budget=b,
        mc_passes=mc_passes,
        shortlist_min_disagreement=shortlist_min_disagreement,
        seed=seed,
    )

    if len(shortlist_rows) == b:
        selected_ids = [pool_ids[int(r)] for r in shortlist_rows]
        return selected_ids, raw_shortlist_size, est_lookup

    shortlist_embs = embeddings[shortlist_rows]
    cluster_ids, _centroids, sq_dists, _used = run_kmeans_embeddings(
        shortlist_embs, k=b, seed=seed, n_init=kmeans_n_init, backend=backend
    )

    chosen_local: List[int] = []
    chosen_local_set = set()
    for c_idx in range(b):
        members = np.flatnonzero(cluster_ids == c_idx)
        if len(members) == 0:
            continue
        by_dist = sorted(
            members.tolist(),
            key=lambda m: (float(sq_dists[m]), str(pool_ids[int(shortlist_rows[m])])),
        )
        top_members = by_dist[: min(int(top_k_per_cluster), len(by_dist))]
        # Highest a_i; tie-break by smaller distance, then ID
        best_m = min(
            top_members,
            key=lambda m: (
                -float(acq_score[int(shortlist_rows[m])]),
                float(sq_dists[m]),
                str(pool_ids[int(shortlist_rows[m])]),
            ),
        )
        if best_m not in chosen_local_set:
            chosen_local.append(best_m)
            chosen_local_set.add(best_m)

    if len(chosen_local) < b:
        unselected_local = [
            m for m in range(len(shortlist_rows)) if m not in chosen_local_set
        ]
        unselected_local.sort(
            key=lambda m: (
                -float(acq_score[int(shortlist_rows[m])]),
                float(sq_dists[m]),
                str(pool_ids[int(shortlist_rows[m])]),
            )
        )
        for m in unselected_local[: b - len(chosen_local)]:
            chosen_local.append(m)
            chosen_local_set.add(m)

    selected_ids = [pool_ids[int(shortlist_rows[m])] for m in chosen_local]
    assert len(selected_ids) == b and len(set(selected_ids)) == b
    return selected_ids, raw_shortlist_size, est_lookup

