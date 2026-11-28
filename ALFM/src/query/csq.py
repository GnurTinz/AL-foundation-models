"""Candidate Set Query (CSQ) conformal calibration and cost kernel.

Implements:
- Nonconformity scores and empirical/finite-sample quantiles (CSQ Sec. 3.2, Eq. 4-7)
- Candidate label set construction with empty-set top-1 fallback
- Realized two-step annotation cost kernel (CSQ Sec. 3.1, Eq. 1)
- Alpha grid search optimizer
- Optional expected cost estimator for cost-aware acquisition (CSQ Eq. 8)
"""

from __future__ import annotations

import math
from typing import Iterable
from typing import Sequence
from typing import Tuple

import numpy as np
from numpy.typing import ArrayLike
from numpy.typing import NDArray


DEFAULT_ALPHA_GRID: Tuple[float, ...] = (
    0.0,
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
)


def validate_probabilities(p: ArrayLike, atol: float = 1e-3) -> NDArray[np.float64]:
    """Validate class probability matrix [n, C] and return float64 copy/view."""
    arr = np.asarray(p, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"probabilities must be 2D [n, C], got shape {arr.shape}")
    if arr.shape[1] < 2:
        raise ValueError(f"num_classes must be >= 2, got {arr.shape[1]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("probabilities must be finite")
    if np.any(arr < -1e-9):
        raise ValueError("probabilities must be non-negative")
    if arr.shape[0] > 0:
        row_sums = arr.sum(axis=1)
        if not np.allclose(row_sums, 1.0, atol=atol, rtol=1e-4):
            max_dev = float(np.max(np.abs(row_sums - 1.0)))
            raise ValueError(
                f"probability rows must sum to ~1.0 (max deviation {max_dev:.6g})"
            )
    return arr


def validate_labels(y: ArrayLike, n: int, num_classes: int) -> NDArray[np.int64]:
    """Validate 1D integer class IDs in [0, num_classes)."""
    arr = np.asarray(y)
    if arr.ndim != 1 or arr.shape != (n,):
        raise ValueError(f"labels must have shape ({n},), got {arr.shape}")
    if arr.dtype == np.bool_ or arr.dtype.kind not in ("i", "u"):
        raise ValueError(f"labels must be integer dtype, got {arr.dtype}")
    arr_i64 = arr.astype(np.int64, copy=False)
    if n > 0 and (np.any(arr_i64 < 0) or np.any(arr_i64 >= num_classes)):
        raise ValueError(
            f"labels must be in [0, {num_classes - 1}], got range "
            f"[{int(arr_i64.min())}, {int(arr_i64.max())}]"
        )
    return arr_i64


def candidate_mask_with_audit(
    p: ArrayLike, q: float
) -> Tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Construct candidate label mask [n, C] and empty-before-fallback audit flags.

    Uses `(1.0 - p) <= q` in float64 to match nonconformity score ties accurately.
    When `q == 1.0`, returns all-True (Conventional Query).
    If any row is empty before fallback, adds argmax(p) (smallest class ID on ties).
    """
    p_arr = validate_probabilities(p)
    q_f = float(q)
    if not math.isfinite(q_f) or q_f < 0.0 or q_f > 1.0:
        raise ValueError(f"quantile q must be in [0.0, 1.0], got {q}")

    n = p_arr.shape[0]
    if q_f == 1.0:
        return np.ones(p_arr.shape, dtype=np.bool_), np.zeros(n, dtype=np.bool_)

    mask: NDArray[np.bool_] = (1.0 - p_arr) <= q_f
    empty: NDArray[np.bool_] = ~mask.any(axis=1)
    if np.any(empty):
        rows = np.flatnonzero(empty)
        # np.argmax breaks ties by choosing the smallest class index
        mask[rows, p_arr[rows].argmax(axis=1)] = True
    return mask, empty


def candidate_mask(p: ArrayLike, q: float) -> NDArray[np.bool_]:
    """Construct candidate label mask [n, C] given probabilities p and quantile q."""
    mask, _ = candidate_mask_with_audit(p, q)
    return mask


def actual_cost(mask: ArrayLike, y: ArrayLike) -> NDArray[np.float64]:
    """Compute realized annotation cost in bits per CSQ Sec. 3.1 Eq. (1).

    For candidate set S_i of size k_i = |S_i| and ground-truth label y_i:
    - k_i == C (CQ): log2(C)
    - 1 <= k_i < C and y_i in S_i (CSQ hit): log2(k_i + 1)
    - 1 <= k_i < C and y_i not in S_i (CSQ miss): log2(k_i + 1) + log2(C - k_i)
    """
    mask_arr = np.asarray(mask)
    if mask_arr.ndim != 2 or mask_arr.dtype != np.bool_:
        raise ValueError("mask must be boolean [n, C]")
    n, num_classes = mask_arr.shape
    if num_classes < 2:
        raise ValueError("invalid number of classes: must be >= 2")
    y_arr = validate_labels(y, n, num_classes)

    if n == 0:
        return np.empty((0,), dtype=np.float64)

    k = mask_arr.sum(axis=1)
    if np.any(k < 1):
        raise ValueError("empty candidate set: apply fallback before querying")

    hit = mask_arr[np.arange(n), y_arr]
    cost = np.full(n, math.log2(num_classes), dtype=np.float64)
    partial = k < num_classes
    cost[partial] = np.log2(k[partial] + 1)
    miss = partial & ~hit
    cost[miss] += np.log2(num_classes - k[miss])
    return cost


def _quantile_from_sorted_scores(
    sorted_scores: NDArray[np.float64], alpha: float, mode: str = "empirical"
) -> float:
    if not math.isfinite(alpha) or alpha < 0.0 or alpha >= 1.0:
        raise ValueError(f"alpha must be in [0, 1), got {alpha}")
    if mode not in ("empirical", "finite_sample"):
        raise ValueError(
            f"quantile mode must be 'empirical' or 'finite_sample', got {mode!r}"
        )
    n = len(sorted_scores)
    if alpha == 0.0 or n == 0:
        return 1.0
    j = math.ceil((n + (1 if mode == "finite_sample" else 0)) * (1.0 - alpha) - 1e-12)
    if j > n:
        return 1.0
    return float(sorted_scores[max(1, j) - 1])


def conformal_q(
    p_cal: ArrayLike,
    y_cal: ArrayLike,
    alpha: float,
    mode: str = "empirical",
) -> float:
    """Compute conformal quantile q_alpha from calibration probabilities and labels."""
    if not math.isfinite(alpha) or alpha < 0.0 or alpha >= 1.0:
        raise ValueError(f"alpha must be in [0, 1), got {alpha}")
    if mode not in ("empirical", "finite_sample"):
        raise ValueError(
            f"quantile mode must be 'empirical' or 'finite_sample', got {mode!r}"
        )
    p_arr = validate_probabilities(p_cal)
    n, num_classes = p_arr.shape
    y_arr = validate_labels(y_cal, n, num_classes)
    if alpha == 0.0 or n == 0:
        return 1.0
    scores = np.sort(1.0 - p_arr[np.arange(n), y_arr])
    return _quantile_from_sorted_scores(scores, alpha, mode=mode)


def fit_csq(
    p_cal: ArrayLike,
    y_cal: ArrayLike,
    alpha_grid: Iterable[float] = DEFAULT_ALPHA_GRID,
    mode: str = "empirical",
    min_cal: int = 20,
) -> Tuple[float, float]:
    """Grid-search alpha in [0, 1) to minimize mean realized cost on D_cal.

    Always includes alpha=0.0 (CQ) in the grid.
    Falls back to (0.0, 1.0) if len(y_cal) < min_cal.
    Breaks cost ties deterministically in favor of smaller alpha.
    Pre-sorts nonconformity scores once for O(n log n + G n C) efficiency.
    """
    p_arr = validate_probabilities(p_cal)
    n, num_classes = p_arr.shape
    y_arr = validate_labels(y_cal, n, num_classes)
    if mode not in ("empirical", "finite_sample"):
        raise ValueError(
            f"quantile mode must be 'empirical' or 'finite_sample', got {mode!r}"
        )
    if n < min_cal:
        return 0.0, 1.0

    grid = sorted({float(a) for a in alpha_grid} | {0.0})
    for a in grid:
        if not math.isfinite(a) or a < 0.0 or a >= 1.0:
            raise ValueError(f"alpha grid entries must lie in [0, 1), got {a}")

    sorted_scores = np.sort(1.0 - p_arr[np.arange(n), y_arr])
    best_cost = float("inf")
    best_alpha = 0.0
    best_q = 1.0

    for alpha in grid:
        q = _quantile_from_sorted_scores(sorted_scores, alpha, mode=mode)
        mask = candidate_mask(p_arr, q)
        mean_cost = float(actual_cost(mask, y_arr).mean())
        if mean_cost < best_cost - 1e-10:
            best_cost = mean_cost
            best_alpha = alpha
            best_q = q

    return best_alpha, best_q


def estimate_expected_cost(
    p: ArrayLike, q_prev: float, alpha_prev: float
) -> NDArray[np.float64]:
    """Estimate expected annotation cost per sample using CSQ Eq. (8).

    Uses only thresholds available BEFORE querying (q_prev, alpha_prev);
    never accesses hidden ground-truth labels.
    """
    p_arr = validate_probabilities(p)
    n, num_classes = p_arr.shape
    if n == 0:
        return np.empty((0,), dtype=np.float64)
    if not math.isfinite(alpha_prev) or alpha_prev < 0.0 or alpha_prev >= 1.0:
        raise ValueError(f"alpha_prev must be in [0, 1), got {alpha_prev}")

    mask = candidate_mask(p_arr, q_prev)
    k = mask.sum(axis=1)
    est = np.full(n, math.log2(num_classes), dtype=np.float64)
    partial = k < num_classes
    est[partial] = np.log2(k[partial] + 1) + float(alpha_prev) * np.log2(
        num_classes - k[partial]
    )
    return est


def cost_aware_acquisition_score(
    disagreement_ratio: ArrayLike,
    estimated_cost: ArrayLike,
    beta: float = 0.3,
) -> NDArray[np.float64]:
    """Compute cost-aware acquisition score a_i = (1 + u_i)^beta / c_hat_i (Sec. 7)."""
    u = np.asarray(disagreement_ratio, dtype=np.float64)
    c_hat = np.asarray(estimated_cost, dtype=np.float64)
    if u.shape != c_hat.shape:
        raise ValueError(f"shape mismatch: u {u.shape} vs c_hat {c_hat.shape}")
    if np.any(c_hat <= 0.0) or not np.all(np.isfinite(c_hat)):
        raise ValueError("estimated_cost must be positive and finite")
    return np.power(1.0 + u, float(beta)) / c_hat


def compute_calibration_size(
    batch_size: int, calibration_fraction: float = 0.20, min_calibration_size: int = 20
) -> int:
    """Compute calibration subset size for a round batch (Sec. 5).

    If batch_size >= 2: n_cal = min(b - 1, max(min_cal, ceil(cal_fraction * b))).
    Returns 0 (CQ fallback) if batch_size < 2 or n_cal < min_cal.
    """
    if batch_size < 2:
        return 0
    n_cal = min(
        batch_size - 1,
        max(min_calibration_size, math.ceil(calibration_fraction * batch_size)),
    )
    if n_cal < min_calibration_size:
        return 0
    return int(n_cal)


def normalize_alpha_grid(alpha_grid: Sequence[float]) -> Tuple[float, ...]:
    """Return sorted unique float tuple including 0.0."""
    vals = sorted({float(a) for a in alpha_grid} | {0.0})
    for a in vals:
        if not math.isfinite(a) or a < 0.0 or a >= 1.0:
            raise ValueError(f"invalid alpha in grid: {a}")
    return tuple(vals)

