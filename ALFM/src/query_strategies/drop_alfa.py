"""drop_alfa query strategy: ALFA-Mix with internal-encoder dropout anchors.

For every unlabeled sample ``u`` with main embedding ``z_u`` and ``m`` cached
internal-encoder dropout embeddings ``z_u^(k)`` (see ``ALFM.src.models.internal_dropout``):

1. ``y*_u = argmax f_c(z_u)`` and ``g_u = grad_{z_u} CE(f_c(z_u), y*_u)`` are computed
   once, through exactly the same code path as the repo's ``alfamix`` strategy
   (``ClassifierWrapper.get_alpha_grad``, classifier in eval mode, no classifier dropout).
2. For each branch ``k``: ``Delta = z_u^(k) - z_u``,
   ``alpha_hat = eps * ||Delta|| / (||g_u|| + delta) * (g_u / Delta)`` (0 where
   ``|Delta| <= delta``), ``alpha* = clip(alpha_hat, 0, 1 - delta)`` and
   ``z~ = alpha* * z_u^(k) + (1 - alpha*) * z_u``.
3. ``u`` is a candidate if any of its ``m`` mixed embeddings flips the prediction.
4. ``B`` candidates are picked with Faiss K-Means (closest unique point per centroid)
   on the main embeddings; if ``|I| < B`` the remainder is drawn uniformly at random
   from the non-candidate unlabeled pool.

As in ``alfamix``, "embedding" means the classifier's input embedding, i.e. the output
of ``classifier.feature_extractor`` applied to the frozen backbone features (for the
default ``linear_classifier`` this is a non-affine BatchNorm of the backbone features).
Dropout embeddings are mapped through the same (eval-mode) feature extractor.
"""

import logging
import time
from typing import Any
from typing import Dict
from typing import List
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from ALFM.src.clustering.kmeans import select_unique_nearest_to_centroids
from ALFM.src.models.internal_dropout import load_dropout_features
from ALFM.src.query_strategies.base_query import BaseQuery


DELTA = 1e-8


def compute_alpha_star(
    z: torch.Tensor,
    z_drop: torch.Tensor,
    grad: torch.Tensor,
    eps: float,
    delta: float = DELTA,
) -> torch.Tensor:
    """Closed-form ALFA-Mix interpolation weights towards each dropout branch.

    Args:
        z: main embeddings, shape (B, D).
        z_drop: dropout embeddings, shape (B, m, D).
        grad: CE-loss gradients w.r.t. ``z`` (pseudo-labels), shape (B, D).
        eps: mixing budget epsilon.
        delta: numerical stability constant.

    Returns:
        alpha* of shape (B, m, D), with ``0 <= alpha* < 1`` everywhere.
    """
    diff = z_drop - z.unsqueeze(1)  # Delta^(k), (B, m, D)
    diff_norm = torch.linalg.vector_norm(diff, dim=-1, keepdim=True)  # (B, m, 1)
    grad_norm = torch.linalg.vector_norm(grad, dim=-1, keepdim=True).unsqueeze(1)

    valid = diff.abs() > delta  # zero-guard: |Delta_j| <= delta -> alpha_j = 0
    safe_diff = torch.where(valid, diff, torch.ones_like(diff))
    alpha_hat = eps * diff_norm / (grad_norm + delta) * (grad.unsqueeze(1) / safe_diff)
    alpha_hat = torch.where(valid, alpha_hat, torch.zeros_like(alpha_hat))

    # 1 - 1e-8 rounds to exactly 1.0 in float32, so use the largest representable
    # value strictly below 1 when the dtype cannot resolve 1 - delta.
    upper = 1.0 - max(delta, torch.finfo(alpha_hat.dtype).eps)
    return alpha_hat.clamp(min=0.0, max=upper)


def mix_features(
    z: torch.Tensor, z_drop: torch.Tensor, alpha: torch.Tensor
) -> torch.Tensor:
    """``z~^(k) = alpha* * z^(k) + (1 - alpha*) * z`` -> shape (B, m, D)."""
    return alpha * z_drop + (1 - alpha) * z.unsqueeze(1)


class DropAlfa(BaseQuery):
    """ALFA-Mix feature mixing towards internal-encoder dropout embeddings."""

    def __init__(
        self,
        drop_alfa_m: int = 5,
        encoder_drop_rate: float = 0.2,
        alpha_eps: Optional[float] = None,
        batch_size: int = 4096,
        vector_file: Optional[str] = None,
        drop_features: Optional[NDArray[Any]] = None,
        **params: Any,
    ) -> None:
        """Create the drop_alfa sampler.

        Args:
            drop_alfa_m (int): number m of internal-encoder dropout branches.
            encoder_drop_rate (float): dropout rate rho used during extraction
                (selects the matching cache file).
            alpha_eps (Optional[float]): mixing budget epsilon. ``None`` uses the
                repo's alfamix default ``0.2 / sqrt(D)``.
            batch_size (int): number of unlabeled samples processed per GPU chunk.
            vector_file (Optional[str]): main HDF feature file; the dropout cache is
                located next to it (see ``dropout_cache_paths``).
            drop_features (Optional[NDArray]): pre-loaded (N, m, D) dropout
                embeddings (bypasses the cache lookup; used in tests).
        """
        super().__init__(**params)
        num_samples, D = self.features.shape

        self.m = int(drop_alfa_m)
        self.rho = float(encoder_drop_rate)
        self.eps = 0.2 / np.sqrt(D) if alpha_eps is None else float(alpha_eps)
        self.batch_size = int(batch_size)
        self.history: List[Dict[str, Any]] = []

        if drop_features is None:
            if vector_file is None:
                raise ValueError("drop_alfa requires 'vector_file' or 'drop_features'")
            drop_features = load_dropout_features(
                vector_file, self.m, self.rho, expected_shape=(num_samples, D)
            )

        if tuple(drop_features.shape) != (num_samples, self.m, D):
            raise ValueError(
                f"drop_features has shape {tuple(drop_features.shape)}, "
                + f"expected {(num_samples, self.m, D)}"
            )

        self.drop_features = drop_features
        logging.info(
            f"drop_alfa: m={self.m}, rho={self.rho}, eps={self.eps:.6f}, D={D}"
        )

    def meta_dict(self) -> Dict[str, Any]:
        return {
            "num_candidates": None,
            "candidate_ratio": None,
            "num_fallback": None,
            "query_time_s": None,
        }

    def _amp_dtype(self, device: torch.device) -> Optional[torch.dtype]:
        """Autocast dtype matching the trainer precision used for z_u (if any)."""
        trainer_cfg = getattr(self.model, "trainer_cfg", None)
        precision = str(getattr(trainer_cfg, "precision", "32")) if trainer_cfg else "32"

        if device.type != "cuda":
            return None
        if "bf16" in precision:
            return torch.bfloat16
        if "16" in precision:
            return torch.float16
        return None

    @torch.no_grad()
    def _get_candidates(
        self,
        unlabeled_indices: NDArray[np.int64],
        z_u: torch.Tensor,
        grads: torch.Tensor,
        y_star: torch.Tensor,
    ) -> torch.Tensor:
        """Return a boolean mask over the unlabeled pool: True if any branch flips."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        classifier = self.model.classifier
        feature_extractor, linear = classifier.feature_extractor, classifier.linear

        modes = {mod: mod.training for mod in classifier.modules()}
        params = list(classifier.parameters()) + list(classifier.buffers())
        orig_device = params[0].device if params else torch.device("cpu")
        classifier.eval()  # BatchNorm running stats, no classifier dropout
        classifier.to(device)

        amp_dtype = self._amp_dtype(device)
        flips = torch.zeros(len(unlabeled_indices), dtype=torch.bool)

        try:
            for start in range(0, len(unlabeled_indices), self.batch_size):
                end = start + self.batch_size
                idx = unlabeled_indices[start:end]

                raw = np.asarray(self.drop_features[idx], dtype=np.float32)
                raw_t = torch.from_numpy(raw).to(device)  # (b, m, D) backbone space
                b, m, D = raw_t.shape

                with torch.autocast(
                    device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None
                ):
                    z_drop = feature_extractor(raw_t.reshape(b * m, D))
                z_drop = z_drop.float().reshape(b, m, -1)  # classifier embedding space

                z = z_u[start:end].to(device).float()
                g = grads[start:end].to(device).float()
                ys = y_star[start:end].to(device)

                alpha = compute_alpha_star(z, z_drop, g, self.eps)
                z_mix = mix_features(z, z_drop, alpha)

                y_mix = linear(z_mix.reshape(b * m, -1)).argmax(dim=1).reshape(b, m)
                flips[start:end] = (y_mix != ys.unsqueeze(1)).any(dim=1).cpu()
        finally:
            classifier.to(orig_device)
            for mod, mode in modes.items():
                mod.train(mode)

        return flips

    def query(self, num_samples: int) -> NDArray[np.bool_]:
        """Select a new set of datapoints to be labeled.

        Args:
            num_samples (int): The number of samples to select.

        Returns:
            NDArray[np.bool_]: A boolean mask for the selected samples.
        """
        start_time = time.perf_counter()
        self.meta_data = self.meta_dict()
        unlabeled_indices = np.flatnonzero(~self.labeled_pool)
        num_unlabeled = len(unlabeled_indices)

        if num_samples > num_unlabeled:
            raise ValueError(
                f"num_samples ({num_samples}) is greater than unlabeled pool size ({num_unlabeled})"
            )

        # main prediction + CE gradient, identical to the alfamix code path
        probs, z_u, grads = self.model.get_alpha_grad(self.features[unlabeled_indices])
        y_star = probs.argmax(dim=1)

        flips = self._get_candidates(unlabeled_indices, z_u, grads, y_star)
        candidates = torch.nonzero(flips).flatten()
        num_candidates = len(candidates)
        num_fallback = 0

        if num_candidates >= num_samples:
            candidate_vectors = F.normalize(z_u[candidates]).numpy()
            selected = select_unique_nearest_to_centroids(candidate_vectors, num_samples)
            chosen = candidates[selected]

        else:
            num_fallback = num_samples - num_candidates
            logging.warning(
                f"drop_alfa: only |I|={num_candidates} candidates for budget "
                + f"B={num_samples}; filling {num_fallback} slots uniformly at random"
            )
            remaining = torch.nonzero(~flips).flatten()
            idx = np.random.choice(len(remaining), num_fallback, replace=False)
            chosen = torch.cat([candidates, remaining[torch.from_numpy(idx)]])

        mask = np.zeros(len(self.features), dtype=bool)
        mask[unlabeled_indices[chosen.numpy()]] = True

        if mask.sum() != num_samples or (mask & self.labeled_pool).any():
            raise RuntimeError("drop_alfa selection violated uniqueness / pool invariants")

        elapsed = time.perf_counter() - start_time
        self.meta_data = {
            "iteration": int(self.iteration),
            "num_unlabeled": int(num_unlabeled),
            "budget": int(num_samples),
            "num_candidates": int(num_candidates),
            "candidate_ratio": num_candidates / num_unlabeled,
            "num_fallback": int(num_fallback),
            "query_time_s": elapsed,
        }
        self.history.append(dict(self.meta_data))

        logging.info(
            f"drop_alfa [iter {self.iteration}] |I|={num_candidates} "
            + f"(|I|/|D_u|={num_candidates / num_unlabeled:.4f}), B={num_samples}, "
            + f"fallback={num_fallback}, query time={elapsed:.2f}s"
        )
        return mask

