"""Integration tests for active learning CSQ runner, leakage guards, trajectory, and resume."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from typing import Dict
from typing import Tuple

import numpy as np
from numpy.typing import NDArray

from ALFM.src.active_learning.csq_runner import CSQRunConfig
from ALFM.src.active_learning.csq_runner import NumpyLinearHeadBackend
from ALFM.src.active_learning.csq_runner import run_active_learning_csq
from ALFM.src.evaluation.cost_metrics import load_query_log
from ALFM.src.query.csq import actual_cost
from ALFM.src.query.csq import candidate_mask
from ALFM.src.query.oracle import OracleSimulator


def _make_synthetic_dataset(
    n_train: int = 240,
    n_test: int = 80,
    num_classes: int = 12,
    dim: int = 24,
    seed: int = 7,
) -> Tuple[
    NDArray[np.float32], NDArray[np.int64], NDArray[np.float32], NDArray[np.int64]
]:
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((num_classes, dim)) * 2.5
    train_y = rng.integers(0, num_classes, size=n_train, dtype=np.int64)
    test_y = rng.integers(0, num_classes, size=n_test, dtype=np.int64)
    train_x = (
        centers[train_y] + rng.standard_normal((n_train, dim)) * 0.9
    ).astype(np.float32)
    test_x = (
        centers[test_y] + rng.standard_normal((n_test, dim)) * 0.9
    ).astype(np.float32)
    return train_x, train_y, test_x, test_y


class ControlledProbBackend:
    """Deterministic test backend that outputs calibrated probabilities inducing alpha* > 0
    with both hits and misses, and tracks head_version strictly on fit()."""

    def __init__(self, num_classes: int, true_labels: NDArray[np.int64]) -> None:
        self.num_classes = num_classes
        # Stored ONLY to synthesize controlled logits mimicking a trained head of varying confidence;
        # NOT leaked from unqueried oracle calls during selection in real runs.
        self._latent_y = true_labels
        self.head_version = 0

    def fit(
        self, train_x: NDArray[np.float32], train_y: NDArray[np.int64], seed: int
    ) -> None:
        self.head_version += 1

    def evaluate(
        self, test_x: NDArray[np.float32], test_y: NDArray[np.int64]
    ) -> Dict[str, float]:
        return {"accuracy": 0.75}

    def predict_dropquery_mean(
        self,
        features: NDArray[np.float32],
        mc_passes: int,
        dropout: float,
        seed: int,
        chunk_size: int = 4096,
    ) -> Tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
        # Encode sample row index in feature[:, 0] for deterministic test control
        row_ids = features[:, 0].astype(np.int64)
        n = len(row_ids)
        C = self.num_classes
        p_mean = np.full((n, C), 0.08 / (C - 1), dtype=np.float64)
        for i, rid in enumerate(row_ids):
            y = int(self._latent_y[rid])
            if rid % 7 == 0:
                # Deliberate wrong prediction -> guarantees CSQ misses!
                wrong = (y + 1) % C
                p_mean[i, :] = 0.08 / (C - 1)
                p_mean[i, wrong] = 0.92
            else:
                # Confident correct prediction -> guarantees CSQ hits & alpha* > 0!
                p_mean[i, :] = 0.08 / (C - 1)
                p_mean[i, y] = 0.92
        counts = np.full(n, mc_passes, dtype=np.int64)
        return counts, p_mean, p_mean.copy()


class TestALRunnerIntegration(unittest.TestCase):
    def test_two_consecutive_rounds_q_prev_and_no_extra_oracle_calls(self) -> None:
        C = 20
        N = 120
        # Put row index in col 0 for ControlledProbBackend
        rng = np.random.default_rng(12)
        train_x = rng.standard_normal((N, 8)).astype(np.float32)
        train_x[:, 0] = np.arange(N, dtype=np.float32)
        train_y = (np.arange(N) % C).astype(np.int64)
        test_x = rng.standard_normal((20, 8)).astype(np.float32)
        test_y = (np.arange(20) % C).astype(np.int64)

        cfg = CSQRunConfig(
            method="dropquery+csq_mean",
            num_classes=C,
            initial_budget=20,
            query_budget=30,
            num_rounds=2,
            seed=1,
            calibration_fraction=0.40,
            min_calibration_size=10,
            kmeans_backend="numpy",
        )
        backend = ControlledProbBackend(num_classes=C, true_labels=train_y)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            res = run_active_learning_csq(
                train_x, train_y, test_x, test_y, cfg, backend, output_dir=out
            )
            ledger = res["ledger"]
            records = load_query_log(out / "query_log.jsonl")

            # Total labels: 20 initial + 30 round 1 + 30 round 2 = 80
            self.assertEqual(len(records), 80)
            # Grid search MUST NOT issue extra oracle calls!
            self.assertEqual(res["oracle_calls"], 80)
            self.assertEqual(len({r["sample_id"] for r in records}), 80)

            r0 = [r for r in records if r["round_id"] == 0]
            r1_cal = [r for r in records if r["round_id"] == 1 and r["phase"] == "calibration"]
            r1_main = [r for r in records if r["round_id"] == 1 and r["phase"] == "main"]
            r2_cal = [r for r in records if r["round_id"] == 2 and r["phase"] == "calibration"]
            r2_main = [r for r in records if r["round_id"] == 2 and r["phase"] == "main"]

            self.assertEqual(len(r0), 20)
            self.assertEqual(len(r1_cal), 12)
            self.assertEqual(len(r1_main), 18)
            self.assertEqual(len(r2_cal), 12)
            self.assertEqual(len(r2_main), 18)

            # Round 1 calibration uses q_prev=1.0 (CQ)
            self.assertTrue(all(r["quantile_used"] == 1.0 for r in r1_cal))
            self.assertTrue(all(r["alpha_used"] == 0.0 for r in r1_cal))

            # Optimizer must choose alpha* > 0 on round 1 -> CSQ truly active!
            alpha1 = res["round_summaries"][1]["alpha"]
            q1 = res["round_summaries"][1]["quantile"]
            self.assertGreater(alpha1, 0.0)
            self.assertLess(q1, 1.0)
            # Round 1 main uses (alpha1, q1)
            self.assertTrue(all(math.isclose(r["quantile_used"], q1) for r in r1_main))
            self.assertTrue(all(math.isclose(r["alpha_used"], alpha1) for r in r1_main))
            # Round 2 calibration uses round 1's (alpha1, q1) == q_prev!
            self.assertTrue(all(math.isclose(r["quantile_used"], q1) for r in r2_cal))
            self.assertTrue(all(math.isclose(r["alpha_used"], alpha1) for r in r2_cal))

            # Both hits and misses occurred in CSQ queries
            csq_rows = [r for r in records if r["query_type"] == "csq"]
            self.assertGreater(len(csq_rows), 0)
            self.assertTrue(any(r["hit"] for r in csq_rows))
            self.assertTrue(any(not r["hit"] for r in csq_rows))

            # Independent cost verification against Eq. (1)
            indep_total = 0.0
            for r in records:
                m = np.zeros(C, dtype=np.bool_)
                m[r["candidate_class_ids"]] = True
                c_i = float(actual_cost(m[None, :], np.array([r["true_label"]], dtype=np.int64))[0])
                self.assertAlmostEqual(c_i, r["annotation_cost_bits"], places=10)
                indep_total += c_i
            self.assertAlmostEqual(
                indep_total, res["round_summaries"][-1]["cumulative_cost_bits"], places=10
            )
            # Relative cost computed from initial N=120
            expected_rel = 100.0 * indep_total / (N * math.log2(C))
            self.assertAlmostEqual(
                res["round_summaries"][-1]["relative_labeling_cost_pct"],
                expected_rel,
                places=10,
            )
            # Head fit exactly 3 times: round 0, round 1, round 2 (never mid-round!)
            self.assertEqual(backend.head_version, 3)

    def test_trajectory_invariance_and_reproducibility_across_query_modes(self) -> None:
        train_x, train_y, test_x, test_y = _make_synthetic_dataset(
            n_train=180, n_test=60, num_classes=10, dim=16, seed=42
        )
        base_kwargs = dict(
            num_classes=10,
            initial_budget=20,
            query_budget=25,
            num_rounds=2,
            seed=10,
            epochs=25,
            batch_size=32,
            train_dropout=0.5,
            dropout=0.5,
            calibration_fraction=0.25,
            min_calibration_size=6,
            kmeans_backend="numpy",
        )

        results = {}
        for method in ("dropquery+cq", "dropquery+csq_clean", "dropquery+csq_mean"):
            cfg = CSQRunConfig(method=method, **base_kwargs)
            backend = NumpyLinearHeadBackend(
                num_features=16,
                num_classes=10,
                lr=cfg.lr,
                weight_decay=cfg.weight_decay,
                train_dropout=cfg.train_dropout,
                epochs=cfg.epochs,
                batch_size=cfg.batch_size,
            )
            results[method] = run_active_learning_csq(
                train_x, train_y, test_x, test_y, cfg, backend
            )

        # Identical labeled IDs & accuracy per round across all 3 methods (Sec. 8.4!)
        self.assertEqual(
            results["dropquery+cq"]["labeled_ids"],
            results["dropquery+csq_mean"]["labeled_ids"],
        )
        self.assertEqual(
            results["dropquery+cq"]["labeled_ids"],
            results["dropquery+csq_clean"]["labeled_ids"],
        )
        for r_idx in range(3):
            acc_cq = results["dropquery+cq"]["round_summaries"][r_idx]["accuracy"]
            acc_mean = results["dropquery+csq_mean"]["round_summaries"][r_idx]["accuracy"]
            acc_clean = results["dropquery+csq_clean"]["round_summaries"][r_idx]["accuracy"]
            self.assertAlmostEqual(acc_cq, acc_mean, places=12)
            self.assertAlmostEqual(acc_cq, acc_clean, places=12)

        # Reproducibility: repeating dropquery+csq_mean yields identical cost & IDs
        cfg_rep = CSQRunConfig(method="dropquery+csq_mean", **base_kwargs)
        backend_rep = NumpyLinearHeadBackend(
            num_features=16,
            num_classes=10,
            lr=cfg_rep.lr,
            weight_decay=cfg_rep.weight_decay,
            train_dropout=cfg_rep.train_dropout,
            epochs=cfg_rep.epochs,
            batch_size=cfg_rep.batch_size,
        )
        res_rep = run_active_learning_csq(
            train_x, train_y, test_x, test_y, cfg_rep, backend_rep
        )
        self.assertEqual(
            results["dropquery+csq_mean"]["labeled_ids"], res_rep["labeled_ids"]
        )
        self.assertAlmostEqual(
            results["dropquery+csq_mean"]["summary"]["cumulative_cost_bits"],
            res_rep["summary"]["cumulative_cost_bits"],
            places=12,
        )

    def test_ground_truth_leakage_guard(self) -> None:
        # Pass poisoned dummy train_y to runner while giving true labels ONLY to OracleSimulator
        train_x, true_train_y, test_x, test_y = _make_synthetic_dataset(
            n_train=100, n_test=30, num_classes=6, dim=12, seed=99
        )
        poisoned_y = np.full_like(true_train_y, -999)
        cfg = CSQRunConfig(
            method="dropquery+csq_mean",
            num_classes=6,
            initial_budget=12,
            query_budget=15,
            num_rounds=2,
            seed=3,
            epochs=15,
            train_dropout=0.5,
            dropout=0.5,
            calibration_fraction=0.35,
            min_calibration_size=5,
            kmeans_backend="numpy",
        )
        oracle = OracleSimulator(true_train_y, num_classes=6)
        backend = NumpyLinearHeadBackend(
            num_features=12, num_classes=6, epochs=15, train_dropout=0.5
        )
        # If runner ever read train_y directly, fitting on -999 would crash immediately!
        res = run_active_learning_csq(
            train_x, poisoned_y, test_x, test_y, cfg, backend, oracle=oracle
        )
        self.assertEqual(res["oracle_calls"], 12 + 15 + 15)
        self.assertGreater(res["round_summaries"][-1]["accuracy"], 0.0)

    def test_resume_matches_uninterrupted_run_without_double_charge(self) -> None:
        train_x, train_y, test_x, test_y = _make_synthetic_dataset(
            n_train=120, n_test=40, num_classes=8, dim=12, seed=5
        )
        common = dict(
            method="dropquery+csq_mean",
            num_classes=8,
            initial_budget=16,
            query_budget=20,
            seed=1,
            epochs=15,
            train_dropout=0.5,
            dropout=0.5,
            calibration_fraction=0.30,
            min_calibration_size=6,
            kmeans_backend="numpy",
        )

        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            # Uninterrupted 2-round run
            cfg_full = CSQRunConfig(num_rounds=2, **common)
            b_full = NumpyLinearHeadBackend(12, 8, epochs=15, train_dropout=0.5)
            res_full = run_active_learning_csq(
                train_x, train_y, test_x, test_y, cfg_full, b_full, output_dir=Path(tmp1)
            )

            # Interrupted after round 1, then resumed to round 2
            cfg_part = CSQRunConfig(num_rounds=1, **common)
            b_part = NumpyLinearHeadBackend(12, 8, epochs=15, train_dropout=0.5)
            run_active_learning_csq(
                train_x, train_y, test_x, test_y, cfg_part, b_part, output_dir=Path(tmp2)
            )

            b_resume = NumpyLinearHeadBackend(12, 8, epochs=15, train_dropout=0.5)
            res_resumed = run_active_learning_csq(
                train_x,
                train_y,
                test_x,
                test_y,
                cfg_full,
                b_resume,
                output_dir=Path(tmp2),
                resume=True,
            )

            self.assertEqual(res_full["labeled_ids"], res_resumed["labeled_ids"])
            self.assertAlmostEqual(
                res_full["summary"]["cumulative_cost_bits"],
                res_resumed["summary"]["cumulative_cost_bits"],
                places=10,
            )
            self.assertEqual(
                len(load_query_log(Path(tmp2) / "query_log.jsonl")),
                16 + 20 + 20,
            )

    def test_hydra_configs_compose_cleanly(self) -> None:
        from hydra import compose
        from hydra import initialize_config_dir

        conf_dir = str((Path(__file__).resolve().parents[1] / "ALFM" / "conf").resolve())
        with initialize_config_dir(version_base="1.1", config_dir=conf_dir):
            for qs in (
                "dropout",
                "dropquery_csq_mean",
                "dropquery_cq",
                "dropquery_csq_clean",
                "dropquery_csq_mean_fixed_alpha",
                "dropquery_cost_csq_mean",
            ):
                cfg = compose(config_name="al_train", overrides=[f"query_strategy={qs}"])
                self.assertEqual(cfg.query_strategy.name, qs)
                self.assertEqual(cfg.init_strategy.name, "centroid_init")

            smoke_cfg = compose(config_name="al_train_smoke")
            self.assertEqual(smoke_cfg.query_strategy.name, "dropquery_csq_mean")
            self.assertEqual(smoke_cfg.iterations.n, 3)
            self.assertEqual(smoke_cfg.trainer.max_epochs, 5)


if __name__ == "__main__":
    unittest.main()
