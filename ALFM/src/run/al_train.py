"""Active Learning training and experimentation code."""

import logging
import time
from pathlib import Path
from typing import Any
from typing import Dict
from typing import Tuple

import h5py
import numpy as np
import torch
from numpy.typing import NDArray
from omegaconf import DictConfig
from omegaconf import OmegaConf

from ALFM.src.active_learning.csq_runner import ALFMClassifierBackend
from ALFM.src.active_learning.csq_runner import CSQRunConfig
from ALFM.src.active_learning.csq_runner import run_active_learning_csq
from ALFM.src.classifiers.classifier_wrapper import ClassifierWrapper
from ALFM.src.clustering.label_prop import LabelPropagation
from ALFM.src.evaluation.cost_metrics import CostLedger
from ALFM.src.init_strategies.registry import InitType
from ALFM.src.query.csq import DEFAULT_ALPHA_GRID
from ALFM.src.query.oracle import OracleSimulator
from ALFM.src.query_strategies.dropquery_csq import DropQueryCSQBase
from ALFM.src.query_strategies.registry import resolve_query_type
from ALFM.src.run.utils import ExperimentLogger


logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def set_seed(seed: int) -> None:
    """Fix the NumPy and PyTorch seeds.

    Args:
        seed: the value of the random seed.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_vectors(
    vector_file: str,
) -> Tuple[
    NDArray[np.float32], NDArray[np.int64], NDArray[np.float32], NDArray[np.int64]
]:
    with h5py.File(vector_file) as fh:
        train_x = fh["train/features"][()].astype(np.float32)
        train_y = fh["train/labels"][()].astype(np.int64)
        test_x = fh["test/features"][()].astype(np.float32)
        test_y = fh["test/labels"][()].astype(np.int64)

    return train_x, train_y, test_x, test_y


def _build_csq_run_config(cfg: DictConfig, query_cls: type) -> CSQRunConfig:
    params: Dict[str, Any] = (
        OmegaConf.to_container(cfg.query_strategy.params, resolve=True)  # type: ignore[assignment]
        if "params" in cfg.query_strategy and cfg.query_strategy.params is not None
        else {}
    )
    num_classes = int(cfg.dataset.num_classes)
    method = str(
        cfg.query_strategy.get("method", getattr(query_cls, "method_name", "dropquery+csq_mean"))
    )
    alpha_grid = tuple(params.get("alpha_grid", DEFAULT_ALPHA_GRID))
    return CSQRunConfig(
        method=method,
        num_classes=num_classes,
        initial_budget=int(cfg.budget.init) * num_classes,
        query_budget=int(cfg.budget.step) * num_classes,
        num_rounds=max(0, int(cfg.iterations.n) - 1),
        seed=int(cfg.seed),
        lr=float(cfg.classifier.params.lr),
        weight_decay=float(cfg.classifier.params.weight_decay),
        train_dropout=float(cfg.classifier.params.dropout_p),
        epochs=int(cfg.trainer.max_epochs),
        batch_size=int(cfg.dataloader.batch_size),
        mc_passes=int(params.get("mc_passes", 3)),
        dropout=float(params.get("dropout", cfg.classifier.params.dropout_p)),
        shortlist_min_disagreement=params.get("shortlist_min_disagreement", 2),
        kmeans_n_init=int(params.get("kmeans_n_init", 10)),
        kmeans_backend=str(params.get("kmeans_backend", "auto")),
        cost_aware_beta=float(params.get("cost_aware_beta", 0.3)),
        cost_aware_top_k=int(params.get("cost_aware_top_k", 5)),
        calibration_fraction=float(params.get("calibration_fraction", 0.20)),
        min_calibration_size=int(params.get("min_calibration_size", 20)),
        alpha_grid=alpha_grid,
        quantile_mode=str(params.get("quantile_mode", "empirical")),
        fixed_alpha=params.get("fixed_alpha", None),
        inference_chunk_size=int(cfg.dataloader.batch_size),
    )


def al_train(vector_file: str, log_dir: str, cfg: DictConfig) -> None:
    exp_logger = ExperimentLogger(log_dir, cfg)
    set_seed(cfg.seed)
    train_x, train_y, test_x, test_y = load_vectors(vector_file)

    num_classes = int(cfg.dataset.num_classes)
    budget = int(cfg.budget.step) * num_classes  # budget for each iteration
    budget_init = int(cfg.budget.init) * num_classes

    query_strategy = resolve_query_type(cfg.query_strategy.name)
    run_cost_dir = (
        Path(log_dir)
        / "runs"
        / str(cfg.dataset.name)
        / str(cfg.model.name)
        / exp_logger.file_name
    )

    # Route DropQuery + CSQ_mean family through the two-phase calibration & cost runner
    if issubclass(query_strategy.value, DropQueryCSQBase):
        csq_cfg = _build_csq_run_config(cfg, query_strategy.value)
        backend = ALFMClassifierBackend(cfg)
        total_checkpoints = csq_cfg.num_rounds + 1

        def _on_round(row: Dict[str, Any]) -> None:
            scores = {
                "TEST_MulticlassAccuracy": float(
                    row.get("TEST_MulticlassAccuracy", row.get("accuracy") or 0.0)
                ),
                "TEST_MulticlassAUROC": float(row.get("TEST_MulticlassAUROC", 0.0)),
                "TEST_MulticlassF1Score": float(row.get("TEST_MulticlassF1Score", 0.0)),
                "cumulative_cost_bits": float(row["cumulative_cost_bits"]),
                "relative_labeling_cost_pct": float(row["relative_labeling_cost_pct"]),
            }
            exp_logger.log_scores(
                scores,
                int(row["round_id"]) + 1,
                total_checkpoints,
                int(row["num_labeled"]),
            )

        run_active_learning_csq(
            train_x,
            train_y,
            test_x,
            test_y,
            csq_cfg,
            backend,
            output_dir=run_cost_dir,
            round_callback=_on_round,
        )
        return

    # Existing ALFM baseline pipeline (preserved verbatim, with CQ cost ledger attached)
    iterations = np.arange(1, cfg.iterations.n + 1)
    if cfg.iterations.exp:  # exponential number of samples
        iterations = 2 ** (iterations - 1)

    ledger = CostLedger(
        pool_size=len(train_x),
        num_classes=num_classes,
        output_dir=run_cost_dir,
        method=f"{cfg.query_strategy.name}+cq",
        seed=int(cfg.seed),
        run_id=exp_logger.file_name,
    )
    oracle = OracleSimulator(train_y, num_classes=num_classes, ledger=ledger)
    cq_mask = oracle.all_classes_mask()
    cost_total = 0.0

    # create a sampler for the initial pool and query it
    t0 = time.perf_counter()
    init_strategy = InitType[cfg.init_strategy.name]
    init_sampler = init_strategy.value(
        features=train_x, labels=train_y, **cfg.init_strategy.params
    )
    labeled_pool = init_sampler.query(budget_init)
    for sid in np.flatnonzero(labeled_pool).tolist():
        _, cost_i, _ = oracle.query(
            int(sid), cq_mask, round_id=0, phase="initial", alpha=0.0, q=1.0
        )
        cost_total += cost_i

    # create the active learning query strategy
    query_sampler = query_strategy.value(
        features=train_x,
        labels=train_y,
        init_sampler=init_sampler,
        **cfg.query_strategy.params,
    )

    # label propagation
    ssl = LabelPropagation(**cfg.ssl)
    ssl.fit(train_x)

    for i, iteration in enumerate(iterations, 1):
        round_id = i - 1
        t_iter = t0 if round_id == 0 else time.perf_counter()
        ssl_y = ssl.predict(train_y, labeled_pool)

        model = ClassifierWrapper(cfg)
        model.fit(train_x, train_y, labeled_pool, ssl_y)

        scores = model.eval(test_x, test_y)
        exp_logger.log_scores(scores, i, len(iterations), int(labeled_pool.sum()))

        ledger.reconcile_totals(cost_total, int(labeled_pool.sum()))
        ledger.summarize_round(
            round_id=round_id,
            accuracy=float(scores.get("TEST_MulticlassAccuracy", 0.0)),
            alpha=0.0,
            quantile=1.0,
            runtime_sec=time.perf_counter() - t_iter,
        )

        if i == len(iterations):
            ledger.write_summary(extra={"oracle_calls": oracle.num_calls})
            return  # no need to run the query for the last iteration

        # compute how many new samples to query
        budget = int((iterations[i] - iterations[i - 1]) * num_classes * cfg.budget.step)

        query_sampler.update_state(iteration, labeled_pool, model)
        indices = query_sampler.query(budget)
        new_ids = np.flatnonzero(indices & ~labeled_pool).tolist()
        for sid in new_ids:
            _, cost_i, _ = oracle.query(
                int(sid), cq_mask, round_id=i, phase="main", alpha=0.0, q=1.0
            )
            cost_total += cost_i
        labeled_pool |= indices  # update labeled pool
