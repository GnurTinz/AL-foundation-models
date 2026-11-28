"""ALFM BaseQuery adapters for DropQuery + CSQ_mean and its baselines/ablations."""

from __future__ import annotations

from typing import Any
from typing import Dict
from typing import Optional
from typing import Sequence
from typing import Tuple

import numpy as np
from numpy.typing import NDArray

from ALFM.src.query.csq import DEFAULT_ALPHA_GRID
from ALFM.src.query.csq import normalize_alpha_grid
from ALFM.src.query_strategies.base_query import BaseQuery
from ALFM.src.query_strategies.dropquery_core import derive_seed
from ALFM.src.query_strategies.dropquery_core import select_dropquery_batch
from ALFM.src.query_strategies.dropquery_core import select_dropquery_cost_batch


class DropQueryCSQBase(BaseQuery):
    """DropQuery acquisition strategy that caches MC mean probabilities for CSQ.

    Preserves the DropQuery acquisition rule (clean prediction + M inverted
    dropout passes + disagreement shortlist + K-means medoids on raw embeddings)
    and exposes the cached probability matrix for two-step CSQ calibration/querying.
    """

    method_name: str = "dropquery+csq_mean"
    use_csq: bool = True
    prob_source: str = "mc_mean_softmax"
    cost_aware: bool = False

    def __init__(
        self,
        mc_passes: int = 3,
        dropout: float = 0.75,
        shortlist_min_disagreement: Optional[int] = 2,
        kmeans_n_init: int = 10,
        kmeans_backend: str = "auto",
        calibration_fraction: float = 0.20,
        min_calibration_size: int = 20,
        alpha_grid: Sequence[float] = DEFAULT_ALPHA_GRID,
        quantile_mode: str = "empirical",
        fixed_alpha: Optional[float] = None,
        cost_aware_beta: float = 0.3,
        cost_aware_top_k: int = 5,
        seed: int = 1,
        **params: Any,
    ) -> None:
        super().__init__(**params)
        self.mc_passes = int(mc_passes)
        self.dropout = float(dropout)
        self.shortlist_min_disagreement = (
            int(shortlist_min_disagreement)
            if shortlist_min_disagreement is not None
            else None
        )
        self.kmeans_n_init = int(kmeans_n_init)
        self.kmeans_backend = str(kmeans_backend)
        self.calibration_fraction = float(calibration_fraction)
        self.min_calibration_size = int(min_calibration_size)
        self.alpha_grid = normalize_alpha_grid(alpha_grid)
        self.quantile_mode = str(quantile_mode)
        self.fixed_alpha = float(fixed_alpha) if fixed_alpha is not None else None
        self.cost_aware_beta = float(cost_aware_beta)
        self.cost_aware_top_k = int(cost_aware_top_k)
        self.seed = int(seed)

        self.alpha_prev: float = 0.0
        self.q_prev: float = 1.0
        self.last_p_mean_lookup: Dict[int, NDArray[np.float64]] = {}
        self.last_p0_lookup: Dict[int, NDArray[np.float64]] = {}
        self.last_shortlist_size: int = 0

    def _infer_mc_mean(
        self, features: NDArray[np.float32], seed: int
    ) -> Tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
        import torch

        old_p = float(self.model.classifier.dropout.p)
        self.model.classifier.dropout.p = self.dropout
        try:
            p0_t = self.model.get_probs(features, dropout=False).double()
            y0_t = p0_t.argmax(dim=1)
            count_t = torch.zeros_like(y0_t, dtype=torch.long)
            p_mean_t = torch.zeros_like(p0_t, dtype=torch.float64)

            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)

            for _ in range(self.mc_passes):
                pm_t = self.model.get_probs(features, dropout=True).double()
                count_t += (pm_t.argmax(dim=1) != y0_t).long()
                p_mean_t += pm_t / float(self.mc_passes)
        finally:
            self.model.classifier.dropout.p = old_p

        return (
            count_t.cpu().numpy().astype(np.int64),
            p_mean_t.cpu().numpy().astype(np.float64),
            p0_t.cpu().numpy().astype(np.float64),
        )

    def query(self, num_samples: int) -> NDArray[np.bool_]:
        """Select num_samples unlabeled datapoints via DropQuery (caching MC mean probs)."""
        unlabeled_indices = np.flatnonzero(~self.labeled_pool)
        if num_samples > len(unlabeled_indices):
            raise ValueError(
                f"num_samples ({num_samples}) is greater than unlabeled pool size ({len(unlabeled_indices)})"
            )

        pool_ids = [int(i) for i in unlabeled_indices.tolist()]
        features = self.features[unlabeled_indices]
        dropout_seed = derive_seed(self.seed, "dropout", self.iteration)
        counts, p_mean, p0 = self._infer_mc_mean(features, seed=dropout_seed)

        self.last_p_mean_lookup = {
            pool_ids[i]: p_mean[i] for i in range(len(pool_ids))
        }
        self.last_p0_lookup = {pool_ids[i]: p0[i] for i in range(len(pool_ids))}

        kmeans_seed = derive_seed(self.seed, "kmeans", self.iteration)
        if self.cost_aware:
            selected_ids, shortlist_size, _ = select_dropquery_cost_batch(
                pool_ids,
                features,
                counts,
                p_mean,
                num_samples,
                q_prev=self.q_prev,
                alpha_prev=self.alpha_prev,
                mc_passes=self.mc_passes,
                shortlist_min_disagreement=self.shortlist_min_disagreement,
                beta=self.cost_aware_beta,
                top_k_per_cluster=self.cost_aware_top_k,
                seed=kmeans_seed,
                kmeans_n_init=self.kmeans_n_init,
                backend=self.kmeans_backend,
            )
        else:
            selected_ids, shortlist_size = select_dropquery_batch(
                pool_ids,
                features,
                counts,
                num_samples,
                mc_passes=self.mc_passes,
                shortlist_min_disagreement=self.shortlist_min_disagreement,
                seed=kmeans_seed,
                kmeans_n_init=self.kmeans_n_init,
                backend=self.kmeans_backend,
            )

        self.last_shortlist_size = shortlist_size
        mask = np.zeros(len(self.features), dtype=np.bool_)
        mask[selected_ids] = True
        return mask


class DropQueryCSQMean(DropQueryCSQBase):
    """Main method: `dropquery+csq_mean`."""

    method_name = "dropquery+csq_mean"
    use_csq = True
    prob_source = "mc_mean_softmax"
    cost_aware = False


class DropQueryCQ(DropQueryCSQBase):
    """Baseline: `dropquery+cq` with identical DropQuery acquisition trajectory."""

    method_name = "dropquery+cq"
    use_csq = False
    prob_source = "mc_mean_softmax"
    cost_aware = False


class DropQueryCSQClean(DropQueryCSQBase):
    """Ablation: `dropquery+csq_clean` using clean probability p0."""

    method_name = "dropquery+csq_clean"
    use_csq = True
    prob_source = "clean_softmax"
    cost_aware = False


class DropQueryCSQMeanFixedAlpha(DropQueryCSQBase):
    """Ablation: `dropquery+csq_mean_fixed_alpha`."""

    method_name = "dropquery+csq_mean_fixed_alpha"
    use_csq = True
    prob_source = "mc_mean_softmax"
    cost_aware = False


class DropQueryCostCSQMean(DropQueryCSQBase):
    """Optional Sec. 7 variant: `dropquery_cost+csq_mean`."""

    method_name = "dropquery_cost+csq_mean"
    use_csq = True
    prob_source = "mc_mean_softmax"
    cost_aware = True

