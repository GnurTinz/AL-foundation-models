"""Run synthetic_smoke (and local_smoke when local cache & torch are ready).

Verifies:
- Full cold start -> train -> dropout -> shortlist -> K-means -> calibration ->
  alpha search -> main CSQ -> retrain -> ledger reconciliation pipeline
- Trajectory identity between `dropquery+cq`, `dropquery+csq_clean`, and `dropquery+csq_mean`
- Independent verification of `round_metrics.csv` against `query_log.jsonl`
- Presence of both CSQ hits and CSQ misses in the controlled synthetic fixture
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any
from typing import Dict
from typing import List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ALFM.src.active_learning.csq_runner import CSQRunConfig
from ALFM.src.active_learning.csq_runner import NumpyLinearHeadBackend
from ALFM.src.active_learning.csq_runner import run_active_learning_csq
from ALFM.src.evaluation.cost_metrics import load_query_log
from ALFM.src.query.csq import actual_cost


def _independent_reconcile(run_dir: Path, num_classes: int, pool_size: int) -> Dict[str, Any]:
    records = load_query_log(run_dir / "query_log.jsonl")
    with (run_dir / "round_metrics.csv").open("r", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))

    seen = set()
    indep_bits = 0.0
    hits = 0
    misses = 0
    csq_count = 0
    for rec in records:
        sid = rec["sample_id"]
        assert sid not in seen, f"duplicate sample_id {sid}"
        seen.add(sid)
        mask = np.zeros(num_classes, dtype=np.bool_)
        mask[rec["candidate_class_ids"]] = True
        c_i = float(
            actual_cost(mask[None, :], np.asarray([rec["true_label"]], dtype=np.int64))[0]
        )
        assert math.isclose(c_i, float(rec["annotation_cost_bits"]), abs_tol=1e-9, rel_tol=1e-9)
        indep_bits += c_i
        if rec["query_type"] == "csq":
            csq_count += 1
            if rec["hit"]:
                hits += 1
            else:
                misses += 1

    last_csv = csv_rows[-1]
    csv_cum = float(last_csv["cumulative_cost_bits"])
    csv_labeled = int(last_csv["num_labeled"])
    csv_rel = float(last_csv["relative_labeling_cost_pct"])
    expected_rel = 100.0 * indep_bits / (pool_size * math.log2(num_classes))

    assert csv_labeled == len(records), f"{csv_labeled} != {len(records)}"
    assert math.isclose(csv_cum, indep_bits, abs_tol=1e-9, rel_tol=1e-9)
    assert math.isclose(csv_rel, expected_rel, abs_tol=1e-9, rel_tol=1e-9)
    return {
        "records": len(records),
        "independent_cost_bits": indep_bits,
        "csv_cumulative_cost_bits": csv_cum,
        "relative_labeling_cost_pct": csv_rel,
        "csq_queries": csq_count,
        "csq_hits": hits,
        "csq_misses": misses,
    }


def run_synthetic_smoke(output_root: Path, seed: int = 1) -> Dict[str, Any]:
    """Run controlled synthetic multi-class smoke test comparing CQ vs CSQ_mean."""
    rng = np.random.default_rng(2026)
    num_classes = 20
    dim = 32
    n_train = 600
    n_test = 200

    # Separable Gaussian clusters with moderate overlap so head learns fast
    # while still producing real hits and misses under CSQ.
    centers = rng.standard_normal((num_classes, dim)) * 2.2
    train_y = rng.integers(0, num_classes, size=n_train, dtype=np.int64)
    test_y = rng.integers(0, num_classes, size=n_test, dtype=np.int64)
    train_x = (centers[train_y] + rng.standard_normal((n_train, dim)) * 1.15).astype(np.float32)
    test_x = (centers[test_y] + rng.standard_normal((n_test, dim)) * 1.15).astype(np.float32)

    methods = [
        "dropquery+cq",
        "dropquery+csq_mean",
        "dropquery+csq_clean",
        "dropquery_cost+csq_mean",
    ]
    base_kwargs = dict(
        num_classes=num_classes,
        initial_budget=40,
        query_budget=50,
        num_rounds=3,
        seed=seed,
        lr=0.02,
        weight_decay=0.01,
        train_dropout=0.5,
        epochs=40,
        batch_size=64,
        mc_passes=3,
        dropout=0.5,
        shortlist_min_disagreement=2,
        kmeans_n_init=5,
        kmeans_backend="auto",
        calibration_fraction=0.24,
        min_calibration_size=12,
    )

    report: Dict[str, Any] = {
        "profile": "synthetic_smoke",
        "dataset": {
            "N_train": n_train,
            "N_test": n_test,
            "num_classes": num_classes,
            "embedding_dim": dim,
        },
        "methods": {},
    }
    trajectories: Dict[str, List[Any]] = {}
    accuracies: Dict[str, List[float]] = {}

    for method in methods:
        run_dir = output_root / method.replace("+", "__")
        if run_dir.exists():
            for p in run_dir.iterdir():
                if p.is_file():
                    p.unlink()
        cfg = CSQRunConfig(method=method, **base_kwargs)
        backend = NumpyLinearHeadBackend(
            num_features=dim,
            num_classes=num_classes,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            train_dropout=cfg.train_dropout,
            epochs=cfg.epochs,
            batch_size=cfg.batch_size,
        )
        res = run_active_learning_csq(
            train_x, train_y, test_x, test_y, cfg, backend, output_dir=run_dir
        )
        reconciled = _independent_reconcile(run_dir, num_classes, n_train)
        trajectories[method] = res["labeled_ids"]
        accuracies[method] = [float(r["accuracy"]) for r in res["round_summaries"]]
        report["methods"][method] = {
            "output_dir": str(run_dir),
            "oracle_calls": res["oracle_calls"],
            "reconciled": reconciled,
            "rounds": [
                {
                    "round_id": r["round_id"],
                    "num_labeled": r["num_labeled"],
                    "accuracy": round(float(r["accuracy"]), 4),
                    "alpha": r["alpha"],
                    "quantile": round(float(r["quantile"]), 4),
                    "round_cost_bits": round(float(r["round_cost_bits"]), 4),
                    "cumulative_cost_bits": round(float(r["cumulative_cost_bits"]), 4),
                    "relative_labeling_cost_pct": round(
                        float(r["relative_labeling_cost_pct"]), 4
                    ),
                    "saving_vs_cq_pct": (
                        round(float(r["saving_vs_cq_pct"]), 4)
                        if r["saving_vs_cq_pct"] is not None
                        else None
                    ),
                    "round_candidate_size_mean": (
                        round(float(r["round_candidate_size_mean"]), 3)
                        if r["round_candidate_size_mean"] is not None
                        else None
                    ),
                    "round_coverage_csq_only": (
                        round(float(r["round_coverage_csq_only"]), 4)
                        if r["round_coverage_csq_only"] is not None
                        else None
                    ),
                }
                for r in res["round_summaries"]
            ],
        }

    # Verify trajectory identity between dropquery+cq, dropquery+csq_clean, dropquery+csq_mean
    assert trajectories["dropquery+cq"] == trajectories["dropquery+csq_mean"], (
        "dropquery+csq_mean trajectory diverged from dropquery+cq!"
    )
    assert trajectories["dropquery+cq"] == trajectories["dropquery+csq_clean"], (
        "dropquery+csq_clean trajectory diverged from dropquery+cq!"
    )
    assert accuracies["dropquery+cq"] == accuracies["dropquery+csq_mean"]
    assert accuracies["dropquery+cq"] == accuracies["dropquery+csq_clean"]

    # Verify CSQ_mean actually triggered CSQ with >= 1 hit and >= 1 miss
    csq_rec = report["methods"]["dropquery+csq_mean"]["reconciled"]
    assert csq_rec["csq_queries"] > 0, "CSQ was never activated in synthetic smoke!"
    assert csq_rec["csq_hits"] > 0, "Expected at least one CSQ hit in synthetic smoke!"
    assert csq_rec["csq_misses"] > 0, "Expected at least one CSQ miss in synthetic smoke!"

    report["trajectory_invariance_check"] = "PASS"
    report["ledger_reconciliation_check"] = "PASS"
    report_path = output_root / "synthetic_smoke_report.json"
    output_root.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DropQuery + CSQ_mean smoke tests.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "ALFM" / "logs" / "synthetic_smoke",
        help="Output directory for synthetic smoke artifacts",
    )
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    report = run_synthetic_smoke(args.output_dir, seed=args.seed)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

