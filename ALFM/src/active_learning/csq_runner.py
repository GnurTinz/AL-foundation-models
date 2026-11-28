"""Active Learning + CSQ_mean end-to-end runner (DropQuery_CSQ_mean_local.md Sec. 5).

Supports:
- `dropquery+csq_mean` (main method)
- `dropquery+cq` (baseline with identical DropQuery acquisition trajectory)
- `dropquery+csq_clean` (ablation using clean p0)
- `dropquery+csq_mean_fixed_alpha` (ablation with fixed alpha)
- `dropquery_cost+csq_mean` (optional cost-aware DropQuery, Sec. 7)
- `random+cq` (random baseline)

Enforces:
- Strict RNG stream isolation (init / train / dropout / kmeans / calibration)
- Strict ground-truth encapsulation via OracleSimulator
- Zero head mutation between inference, calibration, and main query phases
- Exact per-sample cost accounting and ledger reconciliation
- Resume from checkpoint without double-charging
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any
from typing import Callable
from typing import Dict
from typing import List
from typing import Optional
from typing import Protocol
from typing import Sequence
from typing import Tuple

import numpy as np
from numpy.typing import NDArray

from ALFM.src.evaluation.cost_metrics import CostLedger
from ALFM.src.evaluation.cost_metrics import SampleID
from ALFM.src.query.csq import DEFAULT_ALPHA_GRID
from ALFM.src.query.csq import candidate_mask_with_audit
from ALFM.src.query.csq import compute_calibration_size
from ALFM.src.query.csq import conformal_q
from ALFM.src.query.csq import estimate_expected_cost
from ALFM.src.query.csq import fit_csq
from ALFM.src.query.csq import normalize_alpha_grid
from ALFM.src.query.oracle import OracleSimulator
from ALFM.src.query_strategies.dropquery_core import centroid_init_select
from ALFM.src.query_strategies.dropquery_core import derive_seed
from ALFM.src.query_strategies.dropquery_core import predict_dropquery_mean_numpy
from ALFM.src.query_strategies.dropquery_core import select_dropquery_batch
from ALFM.src.query_strategies.dropquery_core import select_dropquery_cost_batch


SUPPORTED_METHODS = (
    "dropquery+csq_mean",
    "dropquery+cq",
    "dropquery+csq_clean",
    "dropquery+csq_mean_fixed_alpha",
    "dropquery_cost+csq_mean",
    "random+cq",
)


@dataclass
class CSQRunConfig:
    """Configuration for a DropQuery + CSQ active learning run."""

    method: str = "dropquery+csq_mean"
    num_classes: int = 100
    initial_budget: int = 100
    query_budget: int = 100
    num_rounds: int = 19
    seed: int = 1
    # Head parameters
    lr: float = 0.01
    weight_decay: float = 0.01
    train_dropout: float = 0.75
    epochs: int = 100
    batch_size: int = 128
    reset_each_round: bool = True
    # DropQuery acquisition parameters
    mc_passes: int = 3
    dropout: float = 0.75
    shortlist_min_disagreement: Optional[int] = 2
    kmeans_n_init: int = 10
    kmeans_backend: str = "auto"
    cost_aware_beta: float = 0.3
    cost_aware_top_k: int = 5
    # CSQ parameters
    calibration_fraction: float = 0.20
    min_calibration_size: int = 20
    alpha_grid: Tuple[float, ...] = field(default_factory=lambda: DEFAULT_ALPHA_GRID)
    quantile_mode: str = "empirical"
    fixed_alpha: Optional[float] = None
    # Chunking / misc
    inference_chunk_size: int = 4096
    full_dataset_size: Optional[int] = None

    def __post_init__(self) -> None:
        if self.method not in SUPPORTED_METHODS:
            raise ValueError(
                f"unsupported method {self.method!r}; expected one of {SUPPORTED_METHODS}"
            )
        self.alpha_grid = normalize_alpha_grid(self.alpha_grid)
        if self.method == "dropquery+csq_mean_fixed_alpha" and self.fixed_alpha is None:
            self.fixed_alpha = 0.10


class LinearHeadBackend(Protocol):
    """Minimal backend interface for training, evaluating, and MC-dropout inference."""

    head_version: int

    def fit(
        self,
        train_x: NDArray[np.float32],
        train_y: NDArray[np.int64],
        seed: int,
    ) -> None:
        ...

    def evaluate(
        self,
        test_x: NDArray[np.float32],
        test_y: NDArray[np.int64],
    ) -> Dict[str, float]:
        ...

    def predict_dropquery_mean(
        self,
        features: NDArray[np.float32],
        mc_passes: int,
        dropout: float,
        seed: int,
        chunk_size: int = 4096,
    ) -> Tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
        ...


class NumpyLinearHeadBackend:
    """Pure-NumPy linear classifier with AdamW and inverted feature dropout.

    Provides a fast, deterministic, PyTorch-free backend for unit tests and
    synthetic smoke tests while faithfully implementing linear head training
    with cross-entropy loss, AdamW weight decay, and inverted feature dropout.
    """

    def __init__(
        self,
        num_features: int,
        num_classes: int,
        *,
        lr: float = 0.01,
        weight_decay: float = 0.01,
        train_dropout: float = 0.75,
        epochs: int = 50,
        batch_size: int = 128,
        reset_each_round: bool = True,
    ) -> None:
        self.num_features = int(num_features)
        self.num_classes = int(num_classes)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.train_dropout = float(train_dropout)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.reset_each_round = bool(reset_each_round)
        self.W: Optional[NDArray[np.float64]] = None
        self.b: Optional[NDArray[np.float64]] = None
        self.head_version: int = 0

    def _init_weights(self, rng: np.random.Generator) -> None:
        bound = 1.0 / math.sqrt(max(1, self.num_features))
        self.W = rng.uniform(
            -bound, bound, size=(self.num_classes, self.num_features)
        ).astype(np.float64)
        self.b = np.zeros(self.num_classes, dtype=np.float64)

    def fit(
        self,
        train_x: NDArray[np.float32],
        train_y: NDArray[np.int64],
        seed: int,
    ) -> None:
        rng = np.random.default_rng(seed)
        if self.reset_each_round or self.W is None or self.b is None:
            self._init_weights(rng)
        assert self.W is not None and self.b is not None

        x = np.asarray(train_x, dtype=np.float64)
        y = np.asarray(train_y, dtype=np.int64)
        n = len(x)
        if n == 0:
            raise ValueError("cannot fit head on empty training set")

        m_w = np.zeros_like(self.W)
        v_w = np.zeros_like(self.W)
        m_b = np.zeros_like(self.b)
        v_b = np.zeros_like(self.b)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        keep_prob = 1.0 - self.train_dropout

        for _epoch in range(self.epochs):
            perm = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                xb = x[idx]
                yb = y[idx]
                bs = len(idx)

                if self.train_dropout > 0.0:
                    mask = (rng.random(xb.shape) >= self.train_dropout).astype(
                        np.float64
                    )
                    xb_drop = (xb * mask) / keep_prob
                else:
                    xb_drop = xb

                logits = xb_drop @ self.W.T + self.b
                logits -= np.max(logits, axis=1, keepdims=True)
                exps = np.exp(logits)
                probs = exps / np.sum(exps, axis=1, keepdims=True)

                grad_logits = probs
                grad_logits[np.arange(bs), yb] -= 1.0
                grad_logits /= float(bs)

                grad_w = grad_logits.T @ xb_drop
                grad_b = grad_logits.sum(axis=0)

                step += 1
                # Decoupled AdamW update
                self.W *= 1.0 - self.lr * self.weight_decay
                m_w = beta1 * m_w + (1.0 - beta1) * grad_w
                v_w = beta2 * v_w + (1.0 - beta2) * (grad_w * grad_w)
                m_w_hat = m_w / (1.0 - beta1**step)
                v_w_hat = v_w / (1.0 - beta2**step)
                self.W -= self.lr * m_w_hat / (np.sqrt(v_w_hat) + eps)

                m_b = beta1 * m_b + (1.0 - beta1) * grad_b
                v_b = beta2 * v_b + (1.0 - beta2) * (grad_b * grad_b)
                m_b_hat = m_b / (1.0 - beta1**step)
                v_b_hat = v_b / (1.0 - beta2**step)
                self.b -= self.lr * m_b_hat / (np.sqrt(v_b_hat) + eps)

        self.head_version += 1

    def evaluate(
        self,
        test_x: NDArray[np.float32],
        test_y: NDArray[np.int64],
    ) -> Dict[str, float]:
        assert self.W is not None and self.b is not None
        x = np.asarray(test_x, dtype=np.float64)
        y = np.asarray(test_y, dtype=np.int64)
        logits = x @ self.W.T + self.b
        preds = np.argmax(logits, axis=1)
        acc = float(np.mean(preds == y)) if len(y) > 0 else 0.0
        return {"accuracy": acc}

    def predict_dropquery_mean(
        self,
        features: NDArray[np.float32],
        mc_passes: int,
        dropout: float,
        seed: int,
        chunk_size: int = 4096,
    ) -> Tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
        assert self.W is not None and self.b is not None
        rng = np.random.default_rng(seed)
        return predict_dropquery_mean_numpy(
            self.W,
            self.b,
            features,
            M=mc_passes,
            rho=dropout,
            rng=rng,
            chunk_size=chunk_size,
        )


class ALFMClassifierBackend:
    """Backend wrapping ALFM's existing ClassifierWrapper + LinearClassifier."""

    def __init__(self, cfg: Any) -> None:
        self.cfg = cfg
        self.model: Any = None
        self.head_version: int = 0

    def fit(
        self,
        train_x: NDArray[np.float32],
        train_y: NDArray[np.int64],
        seed: int,
    ) -> None:
        import torch

        from ALFM.src.classifiers.classifier_wrapper import ClassifierWrapper

        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        self.model = ClassifierWrapper(self.cfg)
        mask = np.ones(len(train_x), dtype=np.bool_)
        self.model.fit(train_x, train_y, mask, ssl_labels=None)
        self.head_version += 1

    def evaluate(
        self,
        test_x: NDArray[np.float32],
        test_y: NDArray[np.int64],
    ) -> Dict[str, float]:
        assert self.model is not None
        scores = self.model.eval(test_x, test_y)
        acc = float(
            scores.get("TEST_MulticlassAccuracy", scores.get("accuracy", 0.0))
        )
        out = {k: float(v) for k, v in scores.items()}
        out["accuracy"] = acc
        return out

    def predict_dropquery_mean(
        self,
        features: NDArray[np.float32],
        mc_passes: int,
        dropout: float,
        seed: int,
        chunk_size: int = 4096,
    ) -> Tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
        import torch

        assert self.model is not None
        # Temporarily set dropout_p to requested inference dropout rate
        old_p = float(self.model.classifier.dropout.p)
        self.model.classifier.dropout.p = float(dropout)
        try:
            p0_t = self.model.get_probs(features, dropout=False).double()
            y0_t = p0_t.argmax(dim=1)
            count_t = torch.zeros_like(y0_t, dtype=torch.long)
            p_mean_t = torch.zeros_like(p0_t, dtype=torch.float64)

            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)

            for _ in range(mc_passes):
                pm_t = self.model.get_probs(features, dropout=True).double()
                count_t += (pm_t.argmax(dim=1) != y0_t).long()
                p_mean_t += pm_t / float(mc_passes)
        finally:
            self.model.classifier.dropout.p = old_p

        return (
            count_t.cpu().numpy().astype(np.int64),
            p_mean_t.cpu().numpy().astype(np.float64),
            p0_t.cpu().numpy().astype(np.float64),
        )


class TorchLinearHeadBackend:
    """Pure-PyTorch GPU/CPU linear head matching ALFM's LinearClassifier architecture.

    Architecture: `Dropout(train_dropout) -> BatchNorm1d(d, affine=False) -> Linear(d, C)`
    trained with AdamW and optional early stopping on training CE loss.
    Designed for environments (such as Google Colab) where native PyTorch is installed
    without requiring PyTorch Lightning 2.0.x.
    """

    def __init__(
        self,
        num_features: int,
        num_classes: int,
        *,
        lr: float = 0.01,
        weight_decay: float = 0.01,
        train_dropout: float = 0.75,
        epochs: int = 200,
        batch_size: int = 128,
        patience: int = 20,
        min_delta: float = 1e-3,
        use_batchnorm: bool = True,
        reset_each_round: bool = True,
        device: Optional[str] = None,
    ) -> None:
        self.num_features = int(num_features)
        self.num_classes = int(num_classes)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.train_dropout = float(train_dropout)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.use_batchnorm = bool(use_batchnorm)
        self.reset_each_round = bool(reset_each_round)
        self._requested_device = device
        self.model: Any = None
        self.head_version: int = 0

    def _resolve_device(self) -> Any:
        import torch

        if self._requested_device is not None:
            return torch.device(self._requested_device)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _build_model(self, device: Any) -> Any:
        from torch import nn

        layers: List[Any] = [nn.Dropout(p=self.train_dropout)]
        if self.use_batchnorm:
            layers.append(nn.BatchNorm1d(self.num_features, affine=False))
        layers.append(nn.Linear(self.num_features, self.num_classes))
        return nn.Sequential(*layers).to(device)

    def fit(
        self,
        train_x: NDArray[np.float32],
        train_y: NDArray[np.int64],
        seed: int,
    ) -> None:
        import copy
        import torch
        import torch.nn.functional as F

        device = self._resolve_device()
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

        if self.reset_each_round or self.model is None:
            self.model = self._build_model(device)

        x_t = torch.from_numpy(np.ascontiguousarray(train_x, dtype=np.float32)).to(device)
        y_t = torch.from_numpy(np.ascontiguousarray(train_y, dtype=np.int64)).to(device)
        n = int(x_t.shape[0])
        if n == 0:
            raise ValueError("cannot fit TorchLinearHeadBackend on empty training set")

        opt = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))

        best_loss = float("inf")
        best_state = copy.deepcopy(self.model.state_dict())
        no_improve = 0

        self.model.train()
        for _epoch in range(self.epochs):
            perm = torch.randperm(n, device=device, generator=gen)
            epoch_loss = 0.0
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                xb = x_t[idx]
                yb = y_t[idx]
                # BatchNorm1d fails on batch size 1 during training
                if self.use_batchnorm and xb.shape[0] == 1 and n > 1:
                    continue
                opt.zero_grad(set_to_none=True)
                logits = self.model(xb)
                loss = F.cross_entropy(logits, yb)
                loss.backward()
                opt.step()
                epoch_loss += float(loss.item()) * int(xb.shape[0])

            epoch_loss /= float(max(1, n))
            if epoch_loss < best_loss - self.min_delta:
                best_loss = epoch_loss
                best_state = copy.deepcopy(self.model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if self.patience > 0 and no_improve >= self.patience:
                    break

        self.model.load_state_dict(best_state)
        self.model.eval()
        self.head_version += 1

    def evaluate(
        self,
        test_x: NDArray[np.float32],
        test_y: NDArray[np.int64],
    ) -> Dict[str, float]:
        import torch

        assert self.model is not None
        device = self._resolve_device()
        self.model.eval()

        x_t = torch.from_numpy(np.ascontiguousarray(test_x, dtype=np.float32))
        probs_chunks: List[NDArray[np.float64]] = []
        with torch.no_grad():
            for start in range(0, len(x_t), max(256, self.batch_size)):
                xb = x_t[start : start + max(256, self.batch_size)].to(device)
                logits = self.model(xb).float()
                probs_chunks.append(logits.softmax(dim=-1).cpu().numpy().astype(np.float64))

        probs = np.concatenate(probs_chunks, axis=0)
        preds = np.argmax(probs, axis=1)
        y = np.asarray(test_y, dtype=np.int64)
        acc = float(np.mean(preds == y)) if len(y) > 0 else 0.0

        # Balanced accuracy & macro F1 (pure NumPy, no sklearn required)
        recalls: List[float] = []
        f1s: List[float] = []
        for c in range(self.num_classes):
            tp = int(np.sum((preds == c) & (y == c)))
            fn = int(np.sum((preds != c) & (y == c)))
            fp = int(np.sum((preds == c) & (y != c)))
            if tp + fn > 0:
                recalls.append(tp / float(tp + fn))
            denom = 2 * tp + fp + fn
            if denom > 0:
                f1s.append((2 * tp) / float(denom))

        out: Dict[str, float] = {
            "accuracy": acc,
            "balanced_accuracy": float(np.mean(recalls)) if recalls else 0.0,
            "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        }
        return out

    def predict_dropquery_mean(
        self,
        features: NDArray[np.float32],
        mc_passes: int,
        dropout: float,
        seed: int,
        chunk_size: int = 4096,
    ) -> Tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
        import torch
        from ALFM.src.query_strategies.dropquery_core import predict_dropquery_mean_torch

        assert self.model is not None
        device = self._resolve_device()
        z_t = torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32)).to(device)
        counts_t, p_mean_t, p0_t = predict_dropquery_mean_torch(
            self.model,
            z_t,
            M=mc_passes,
            rho=dropout,
            chunk_size=chunk_size,
            seed=seed,
        )
        return (
            counts_t.cpu().numpy().astype(np.int64),
            p_mean_t.cpu().numpy().astype(np.float64),
            p0_t.cpu().numpy().astype(np.float64),
        )


def _save_checkpoint(
    path: Path,
    *,
    last_completed_round: int,
    alpha_prev: float,
    q_prev: float,
    labeled_ids_ordered: Sequence[SampleID],
    cost_total: float,
) -> None:
    payload = {
        "last_completed_round": int(last_completed_round),
        "alpha_prev": float(alpha_prev),
        "q_prev": float(q_prev),
        "labeled_ids_ordered": list(labeled_ids_ordered),
        "cost_total": float(cost_total),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_active_learning_csq(
    train_x: NDArray[np.float32],
    train_y: NDArray[np.int64],
    test_x: NDArray[np.float32],
    test_y: NDArray[np.int64],
    config: CSQRunConfig,
    backend: LinearHeadBackend,
    *,
    output_dir: Optional[Path] = None,
    sample_ids: Optional[Sequence[SampleID]] = None,
    initial_ids: Optional[Sequence[SampleID]] = None,
    oracle: Optional[OracleSimulator] = None,
    resume: bool = False,
    round_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Run pool-based Active Learning with DropQuery + CSQ_mean and full cost ledger."""
    n_pool = len(train_x)
    if len(train_y) != n_pool:
        raise ValueError("train_x and train_y length mismatch")
    if sample_ids is None:
        all_ids: List[SampleID] = list(range(n_pool))
    else:
        all_ids = list(sample_ids)
        if len(all_ids) != n_pool or len(set(all_ids)) != n_pool:
            raise ValueError("sample_ids must be unique and match len(train_x)")

    id_to_row: Dict[SampleID, int] = {sid: idx for idx, sid in enumerate(all_ids)}
    out_dir = Path(output_dir) if output_dir is not None else None
    ckpt_path = (out_dir / "checkpoint.json") if out_dir is not None else None

    if resume and out_dir is not None and ckpt_path is not None and ckpt_path.exists():
        ledger = CostLedger.resume_from_dir(
            out_dir,
            pool_size=n_pool,
            num_classes=config.num_classes,
            method=config.method,
            seed=config.seed,
            full_dataset_size=config.full_dataset_size or n_pool,
        )
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        start_round = int(ckpt["last_completed_round"]) + 1
        alpha_prev = float(ckpt["alpha_prev"])
        q_prev = float(ckpt["q_prev"])
        D: Dict[SampleID, int] = {
            rec["sample_id"]: int(rec["true_label"]) for rec in ledger.records
        }
        cost_total = float(ckpt["cost_total"])
        ledger.reconcile_totals(cost_total, len(D))
    else:
        ledger = CostLedger(
            pool_size=n_pool,
            num_classes=config.num_classes,
            output_dir=out_dir,
            method=config.method,
            seed=config.seed,
            full_dataset_size=config.full_dataset_size or n_pool,
        )
        start_round = 0
        alpha_prev = 0.0
        q_prev = 1.0
        D = {}
        cost_total = 0.0

    if out_dir is not None:
        (out_dir / "run_config.json").write_text(
            json.dumps(asdict(config), indent=2), encoding="utf-8"
        )

    # Encapsulate ground truth in OracleSimulator (never exposed to acquisition)
    if oracle is None:
        labels_map = {all_ids[i]: int(train_y[i]) for i in range(n_pool)}
        oracle = OracleSimulator(
            labels_map,
            num_classes=config.num_classes,
            ledger=ledger,
            pre_queried_ids=set(D.keys()),
        )
    else:
        if oracle.ledger is None:
            oracle.ledger = ledger

    U = set(all_ids) - set(D.keys())

    def _fit_and_eval(round_id: int) -> Dict[str, float]:
        labeled_ordered = sorted(D.keys(), key=lambda sid: id_to_row[sid])
        rows = np.array([id_to_row[sid] for sid in labeled_ordered], dtype=np.int64)
        y_labeled = np.array([D[sid] for sid in labeled_ordered], dtype=np.int64)
        train_seed = derive_seed(config.seed, "train", round_id)
        backend.fit(train_x[rows], y_labeled, seed=train_seed)
        return backend.evaluate(test_x, test_y)

    # --- Round 0: Cold start (CQ) ---
    if start_round == 0:
        t0 = time.perf_counter()
        if initial_ids is not None:
            A0 = list(initial_ids)
        else:
            sorted_u = sorted(U, key=lambda sid: id_to_row[sid])
            u_rows = np.array([id_to_row[sid] for sid in sorted_u], dtype=np.int64)
            init_seed = derive_seed(config.seed, "init", 0)
            if config.method == "random+cq":
                rng_init = np.random.default_rng(init_seed)
                b0 = min(config.initial_budget, len(sorted_u))
                picks = rng_init.choice(len(sorted_u), size=b0, replace=False)
                A0 = [sorted_u[int(p)] for p in picks]
            else:
                A0 = centroid_init_select(
                    train_x[u_rows],
                    sorted_u,
                    budget_init=config.initial_budget,
                    seed=init_seed,
                    kmeans_n_init=config.kmeans_n_init,
                    backend=config.kmeans_backend,
                )

        cq_mask = oracle.all_classes_mask()
        for sid in A0:
            y_true, cost_i, _rec = oracle.query(
                sid,
                cq_mask,
                round_id=0,
                phase="initial",
                alpha=0.0,
                q=1.0,
                empty_before_fallback=False,
            )
            D[sid] = y_true
            cost_total += cost_i
        U.difference_update(A0)

        eval_scores = _fit_and_eval(round_id=0)
        elapsed = time.perf_counter() - t0
        ledger.reconcile_totals(cost_total, len(D))
        row0 = ledger.summarize_round(
            round_id=0,
            accuracy=eval_scores.get("accuracy"),
            alpha=0.0,
            quantile=1.0,
            shortlist_size=None,
            runtime_sec=elapsed,
            extra_metrics={
                k: v for k, v in eval_scores.items() if k != "accuracy"
            },
        )
        if round_callback is not None:
            round_callback(row0)
        if ckpt_path is not None:
            _save_checkpoint(
                ckpt_path,
                last_completed_round=0,
                alpha_prev=alpha_prev,
                q_prev=q_prev,
                labeled_ids_ordered=sorted(D.keys(), key=lambda sid: id_to_row[sid]),
                cost_total=cost_total,
            )
        start_round = 1
    else:
        # Restored from checkpoint: refit current head on restored D before next round
        if start_round <= config.num_rounds:
            _fit_and_eval(round_id=start_round - 1)

    # --- Acquisition rounds r = 1..R ---
    use_csq = config.method in (
        "dropquery+csq_mean",
        "dropquery+csq_clean",
        "dropquery+csq_mean_fixed_alpha",
        "dropquery_cost+csq_mean",
    )
    prob_source = "p0" if config.method == "dropquery+csq_clean" else "p_mean"

    for r in range(start_round, config.num_rounds + 1):
        b = min(config.query_budget, len(U))
        if b == 0:
            break

        t_round = time.perf_counter()
        head_ver_before = backend.head_version
        ids = sorted(U, key=lambda sid: id_to_row[sid])
        u_rows = np.array([id_to_row[sid] for sid in ids], dtype=np.int64)

        est_cost_lookup: Dict[SampleID, float] = {}
        shortlist_size: Optional[int] = None

        if config.method == "random+cq":
            rng_acq = np.random.default_rng(derive_seed(config.seed, "random_acq", r))
            picks = rng_acq.choice(len(ids), size=b, replace=False)
            A = [ids[int(p)] for p in picks]
            P_lookup: Dict[SampleID, NDArray[np.float64]] = {}
        else:
            dropout_seed = derive_seed(config.seed, "dropout", r)
            counts, p_mean, p0 = backend.predict_dropquery_mean(
                train_x[u_rows],
                mc_passes=config.mc_passes,
                dropout=config.dropout,
                seed=dropout_seed,
                chunk_size=config.inference_chunk_size,
            )
            probs_for_csq = p0 if prob_source == "p0" else p_mean
            P_lookup = {ids[idx]: probs_for_csq[idx] for idx in range(len(ids))}

            kmeans_seed = derive_seed(config.seed, "kmeans", r)
            if config.method == "dropquery_cost+csq_mean":
                A, shortlist_size, est_cost_lookup = select_dropquery_cost_batch(
                    ids,
                    train_x[u_rows],
                    counts,
                    p_mean,
                    b,
                    q_prev=q_prev,
                    alpha_prev=alpha_prev,
                    mc_passes=config.mc_passes,
                    shortlist_min_disagreement=config.shortlist_min_disagreement,
                    beta=config.cost_aware_beta,
                    top_k_per_cluster=config.cost_aware_top_k,
                    seed=kmeans_seed,
                    kmeans_n_init=config.kmeans_n_init,
                    backend=config.kmeans_backend,
                )
            else:
                A, shortlist_size = select_dropquery_batch(
                    ids,
                    train_x[u_rows],
                    counts,
                    b,
                    mc_passes=config.mc_passes,
                    shortlist_min_disagreement=config.shortlist_min_disagreement,
                    seed=kmeans_seed,
                    kmeans_n_init=config.kmeans_n_init,
                    backend=config.kmeans_backend,
                )
                if use_csq:
                    batch_p = np.stack([P_lookup[sid] for sid in A])
                    est_batch = estimate_expected_cost(batch_p, q_prev, alpha_prev)
                    est_cost_lookup = {
                        A[idx]: float(est_batch[idx]) for idx in range(len(A))
                    }

        # Split A into calibration and main phases (isolated calibration RNG!)
        new_labels: Dict[SampleID, int] = {}
        cost_round = 0.0

        if not use_csq:
            cal_ids: List[SampleID] = []
            rest_ids = sorted(A, key=lambda sid: id_to_row[sid])
            alpha, q = 0.0, 1.0
            cq_mask = oracle.all_classes_mask()
            for sid in rest_ids:
                y_true, cost_i, _rec = oracle.query(
                    sid,
                    cq_mask,
                    round_id=r,
                    phase="main",
                    alpha=0.0,
                    q=1.0,
                    empty_before_fallback=False,
                )
                new_labels[sid] = y_true
                cost_round += cost_i
        else:
            n_cal = compute_calibration_size(
                b,
                calibration_fraction=config.calibration_fraction,
                min_calibration_size=config.min_calibration_size,
            )
            if n_cal < config.min_calibration_size or n_cal == 0:
                cal_ids = []
            else:
                cal_rng = np.random.default_rng(
                    derive_seed(config.seed, "calibration", r)
                )
                # Canonical sort of A before sampling so calibration split is order-independent
                A_sorted = sorted(A, key=lambda sid: id_to_row[sid])
                cal_idx = cal_rng.choice(len(A_sorted), size=n_cal, replace=False)
                cal_ids = [A_sorted[int(i)] for i in sorted(cal_idx.tolist())]

            cal_set = set(cal_ids)
            rest_ids = sorted(
                [sid for sid in A if sid not in cal_set],
                key=lambda sid: id_to_row[sid],
            )
            assert set(cal_ids).isdisjoint(rest_ids)
            assert set(cal_ids) | set(rest_ids) == set(A)

            # 1. Query calibration subset using PREVIOUS round's (alpha_prev, q_prev)
            for sid in cal_ids:
                mask_2d, empty_arr = candidate_mask_with_audit(
                    P_lookup[sid][None, :], q_prev
                )
                y_true, cost_i, _rec = oracle.query(
                    sid,
                    mask_2d[0],
                    round_id=r,
                    phase="calibration",
                    alpha=alpha_prev,
                    q=q_prev,
                    empty_before_fallback=bool(empty_arr[0]),
                    estimated_cost_bits=est_cost_lookup.get(sid),
                )
                new_labels[sid] = y_true
                cost_round += cost_i

            # 2. Fit new (alpha, q) on calibration subset (ZERO oracle calls, head unchanged!)
            if cal_ids:
                p_cal = np.stack([P_lookup[sid] for sid in cal_ids])
                y_cal = np.array([new_labels[sid] for sid in cal_ids], dtype=np.int64)
                if config.method == "dropquery+csq_mean_fixed_alpha":
                    assert config.fixed_alpha is not None
                    alpha = float(config.fixed_alpha)
                    q = conformal_q(p_cal, y_cal, alpha, mode=config.quantile_mode)
                else:
                    alpha, q = fit_csq(
                        p_cal,
                        y_cal,
                        alpha_grid=config.alpha_grid,
                        mode=config.quantile_mode,
                        min_cal=config.min_calibration_size,
                    )
            else:
                alpha, q = 0.0, 1.0

            # 3. Query main subset using NEW (alpha, q) on cached P_lookup
            for sid in rest_ids:
                mask_2d, empty_arr = candidate_mask_with_audit(
                    P_lookup[sid][None, :], q
                )
                y_true, cost_i, _rec = oracle.query(
                    sid,
                    mask_2d[0],
                    round_id=r,
                    phase="main",
                    alpha=alpha,
                    q=q,
                    empty_before_fallback=bool(empty_arr[0]),
                    estimated_cost_bits=est_cost_lookup.get(sid),
                )
                new_labels[sid] = y_true
                cost_round += cost_i

        # Verify head was NEVER retrained during inference / calibration / main query
        assert backend.head_version == head_ver_before, (
            "head was mutated during inference/calibration/query before retrain"
        )
        assert len(new_labels) == b and set(new_labels.keys()) == set(A)
        assert set(new_labels.keys()).isdisjoint(D.keys())

        D.update(new_labels)
        U.difference_update(A)
        cost_total += cost_round
        alpha_prev, q_prev = alpha, q

        # Retrain ONLY AFTER both query phases complete
        eval_scores = _fit_and_eval(round_id=r)
        elapsed = time.perf_counter() - t_round
        ledger.reconcile_totals(cost_total, len(D))

        row_r = ledger.summarize_round(
            round_id=r,
            accuracy=eval_scores.get("accuracy"),
            alpha=alpha,
            quantile=q,
            shortlist_size=shortlist_size,
            runtime_sec=elapsed,
            extra_metrics={
                k: v for k, v in eval_scores.items() if k != "accuracy"
            },
        )
        if round_callback is not None:
            round_callback(row_r)
        if ckpt_path is not None:
            _save_checkpoint(
                ckpt_path,
                last_completed_round=r,
                alpha_prev=alpha_prev,
                q_prev=q_prev,
                labeled_ids_ordered=sorted(D.keys(), key=lambda sid: id_to_row[sid]),
                cost_total=cost_total,
            )

    summary = ledger.write_summary(
        extra={"oracle_calls": oracle.num_calls}
    )
    return {
        "summary": summary,
        "round_summaries": ledger.round_summaries,
        "ledger": ledger,
        "labeled_ids": sorted(D.keys(), key=lambda sid: id_to_row[sid]),
        "oracle_calls": oracle.num_calls,
    }

