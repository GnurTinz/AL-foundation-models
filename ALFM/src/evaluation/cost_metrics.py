"""Annotation cost metrics and per-sample query ledger (CSQ Eq. 1 & Sec. 4.1).

Single source of truth for per-sample realized labeling cost records,
round/cumulative cost summaries, JSONL/CSV/JSON persistence, resume
consistency validation, and AULC computation.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any
from typing import Dict
from typing import Iterable
from typing import List
from typing import Optional
from typing import Sequence
from typing import Set
from typing import Tuple
from typing import Union

import numpy as np

from ALFM.src.query.csq import actual_cost


SampleID = Union[int, str]
VALID_PHASES = ("initial", "calibration", "main")


def _normalize_sample_id(sample_id: Any) -> SampleID:
    if isinstance(sample_id, (bool, np.bool_)):
        raise ValueError("sample_id cannot be bool")
    if isinstance(sample_id, np.integer):
        return int(sample_id)
    if isinstance(sample_id, (int, str)):
        return sample_id
    raise ValueError(f"unsupported sample_id type: {type(sample_id).__name__}")


def make_query_record(
    sample_id: SampleID,
    round_id: int,
    phase: str,
    mask: Any,
    y: Any,
    alpha: float,
    q: float,
    *,
    method: Optional[str] = None,
    seed: Optional[int] = None,
    run_id: Optional[str] = None,
    empty_before_fallback: Optional[bool] = None,
    estimated_cost_bits: Optional[float] = None,
) -> Dict[str, Any]:
    """Create a validated per-sample query cost record (Sec. 8.2)."""
    sid = _normalize_sample_id(sample_id)
    mask_arr = np.asarray(mask)
    if mask_arr.ndim != 1 or mask_arr.dtype != np.bool_:
        raise ValueError("expected boolean class mask [C]")
    if not isinstance(y, (int, np.integer)) or isinstance(y, (bool, np.bool_)):
        raise ValueError("expected integer class ID")

    y_int = int(y)
    cost = float(actual_cost(mask_arr[None, :], np.asarray([y_int], dtype=np.int64))[0])
    num_classes = int(len(mask_arr))
    k = int(mask_arr.sum())
    hit = bool(mask_arr[y_int])
    cq = k == num_classes
    first = math.log2(num_classes if cq else k + 1)
    followup = (not cq) and (not hit)
    second = math.log2(num_classes - k) if followup else 0.0

    if not math.isclose(cost, first + second, abs_tol=1e-10, rel_tol=1e-10):
        raise AssertionError(
            f"cost mismatch: actual_cost={cost} vs first+second={first + second}"
        )
    if phase not in VALID_PHASES:
        raise ValueError(f"invalid query phase: {phase!r}")
    if (round_id == 0) != (phase == "initial") or round_id < 0:
        raise ValueError(f"invalid round/phase combination: round={round_id}, phase={phase!r}")
    if phase == "initial" and not cq:
        raise ValueError("initial pool must use conventional query")

    record: Dict[str, Any] = {
        "sample_id": sid,
        "round_id": int(round_id),
        "phase": phase,
        "num_classes": num_classes,
        "candidate_class_ids": np.flatnonzero(mask_arr).tolist(),
        "candidate_size": k,
        "true_label": y_int,
        "hit": hit,
        "query_type": "cq" if cq else "csq",
        "followup_required": followup,
        "first_cost_bits": first,
        "followup_cost_bits": second,
        "annotation_cost_bits": cost,
        "cq_reference_bits": math.log2(num_classes),
        "alpha_used": float(alpha),
        "quantile_used": float(q),
    }
    if method is not None:
        record["method"] = str(method)
    if seed is not None:
        record["seed"] = int(seed)
    if run_id is not None:
        record["run_id"] = str(run_id)
    if empty_before_fallback is not None:
        record["empty_before_fallback"] = bool(empty_before_fallback)
    if estimated_cost_bits is not None:
        record["estimated_cost_bits"] = float(estimated_cost_bits)
    return record


def _safe_mean(values: Sequence[float]) -> Optional[float]:
    return (math.fsum(values) / len(values)) if values else None


def _safe_median(values: Sequence[float]) -> Optional[float]:
    return float(np.median(values)) if values else None


def summarize_cost(
    records: Sequence[Dict[str, Any]], N: int, C: int, round_id: int
) -> Dict[str, Any]:
    """Summarize round and cumulative annotation costs up to round_id (Sec. 8.2)."""
    if N <= 0 or C < 2 or round_id < 0:
        raise ValueError("invalid pool/class/round configuration")

    past = [row for row in records if row["round_id"] <= round_id]
    ids = [row["sample_id"] for row in past]
    if len(set(ids)) != len(ids) or len(ids) > N:
        raise ValueError("duplicate query ID or labeled count exceeds pool")
    if any(row["num_classes"] != C for row in past):
        raise ValueError("class count changed during run")

    current = [row for row in past if row["round_id"] == round_id]
    total = math.fsum(float(row["annotation_cost_bits"]) for row in past)
    round_cost = math.fsum(float(row["annotation_cost_bits"]) for row in current)
    phase_rows = {
        phase: [row for row in current if row["phase"] == phase]
        for phase in VALID_PHASES
    }
    phase_cost = {
        phase: math.fsum(float(row["annotation_cost_bits"]) for row in rows)
        for phase, rows in phase_rows.items()
    }

    n = len(past)
    cq_cost = n * math.log2(C)
    full_cost = N * math.log2(C)
    if not math.isclose(
        round_cost, math.fsum(phase_cost.values()), abs_tol=1e-9, rel_tol=1e-9
    ):
        raise AssertionError("phase total mismatch")

    partial = [row for row in current if row["query_type"] == "csq"]
    cal_rows = phase_rows["calibration"]
    main_rows = phase_rows["main"]
    main_csq_rows = [row for row in main_rows if row["query_type"] == "csq"]
    cal_csq_rows = [row for row in cal_rows if row["query_type"] == "csq"]

    empty_flags = [
        row["empty_before_fallback"]
        for row in current
        if "empty_before_fallback" in row and row["empty_before_fallback"] is not None
    ]

    return {
        "round_id": int(round_id),
        "num_new_labels": len(current),
        "num_labeled": n,
        "num_calibration": len(cal_rows),
        "num_main": len(main_rows),
        "initial_cost_bits": phase_cost["initial"],
        "calibration_cost_bits": phase_cost["calibration"],
        "main_cost_bits": phase_cost["main"],
        "round_cost_bits": round_cost,
        "cumulative_cost_bits": total,
        "full_cq_cost_bits": full_cost,
        "cq_same_count_cost_bits": cq_cost,
        "relative_labeling_cost_pct": 100.0 * total / full_cost,
        "saving_vs_cq_pct": (100.0 * (1.0 - total / cq_cost)) if n else None,
        "mean_cost_per_label_bits": (total / n) if n else None,
        "round_candidate_size_mean": _safe_mean(
            [float(row["candidate_size"]) for row in current]
        ),
        "round_candidate_size_median": _safe_median(
            [float(row["candidate_size"]) for row in current]
        ),
        "round_coverage_all": _safe_mean([1.0 if row["hit"] else 0.0 for row in current]),
        "round_coverage_csq_only": _safe_mean(
            [1.0 if row["hit"] else 0.0 for row in partial]
        ),
        "round_followup_count": sum(1 for row in current if row["followup_required"]),
        "round_full_set_rate": _safe_mean(
            [1.0 if row["query_type"] == "cq" else 0.0 for row in current]
        ),
        "round_empty_before_fallback_rate": (
            _safe_mean([1.0 if flag else 0.0 for flag in empty_flags])
            if empty_flags
            else None
        ),
        "calibration_coverage": _safe_mean(
            [1.0 if row["hit"] else 0.0 for row in cal_rows]
        ),
        "calibration_coverage_csq_only": _safe_mean(
            [1.0 if row["hit"] else 0.0 for row in cal_csq_rows]
        ),
        "calibration_candidate_size_mean": _safe_mean(
            [float(row["candidate_size"]) for row in cal_rows]
        ),
        "main_coverage": _safe_mean([1.0 if row["hit"] else 0.0 for row in main_rows]),
        "main_coverage_csq_only": _safe_mean(
            [1.0 if row["hit"] else 0.0 for row in main_csq_rows]
        ),
        "main_candidate_size_mean": _safe_mean(
            [float(row["candidate_size"]) for row in main_rows]
        ),
    }


ROUND_METRICS_COLUMNS: Tuple[str, ...] = (
    "method",
    "seed",
    "round_id",
    "num_new_labels",
    "num_labeled",
    "pool_size",
    "pool_remaining",
    "num_calibration",
    "num_main",
    "accuracy",
    "alpha",
    "quantile",
    "shortlist_size",
    "initial_cost_bits",
    "calibration_cost_bits",
    "main_cost_bits",
    "round_cost_bits",
    "cumulative_cost_bits",
    "full_cq_cost_bits",
    "cq_same_count_cost_bits",
    "relative_labeling_cost_pct",
    "saving_vs_cq_pct",
    "mean_cost_per_label_bits",
    "round_candidate_size_mean",
    "round_candidate_size_median",
    "round_coverage_all",
    "round_coverage_csq_only",
    "round_followup_count",
    "round_full_set_rate",
    "round_empty_before_fallback_rate",
    "calibration_coverage",
    "calibration_coverage_csq_only",
    "calibration_candidate_size_mean",
    "main_coverage",
    "main_coverage_csq_only",
    "main_candidate_size_mean",
    "runtime_sec",
)


class CostLedger:
    """Append-only per-sample annotation cost ledger with disk persistence & resume."""

    def __init__(
        self,
        pool_size: int,
        num_classes: int,
        output_dir: Optional[Path] = None,
        *,
        method: str = "dropquery+csq_mean",
        seed: int = 1,
        run_id: Optional[str] = None,
        full_dataset_size: Optional[int] = None,
    ) -> None:
        if pool_size <= 0 or num_classes < 2:
            raise ValueError("pool_size must be > 0 and num_classes >= 2")
        self.pool_size = int(pool_size)
        self.full_dataset_size = (
            int(full_dataset_size) if full_dataset_size is not None else int(pool_size)
        )
        self.num_classes = int(num_classes)
        self.method = str(method)
        self.seed = int(seed)
        self.run_id = run_id or f"{self.method}_seed{self.seed}"
        self.output_dir = Path(output_dir) if output_dir is not None else None

        self.records: List[Dict[str, Any]] = []
        self.round_summaries: List[Dict[str, Any]] = []
        self._seen_ids: Set[SampleID] = set()
        self._cumulative_cost_bits: float = 0.0

        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)

    @property
    def query_log_path(self) -> Optional[Path]:
        return (self.output_dir / "query_log.jsonl") if self.output_dir else None

    @property
    def round_metrics_path(self) -> Optional[Path]:
        return (self.output_dir / "round_metrics.csv") if self.output_dir else None

    @property
    def summary_path(self) -> Optional[Path]:
        return (self.output_dir / "summary.json") if self.output_dir else None

    @property
    def seen_ids(self) -> Set[SampleID]:
        return set(self._seen_ids)

    @property
    def num_labeled(self) -> int:
        return len(self.records)

    @property
    def cumulative_cost_bits(self) -> float:
        return math.fsum(float(r["annotation_cost_bits"]) for r in self.records)

    def record_query(
        self,
        sample_id: SampleID,
        round_id: int,
        phase: str,
        mask: Any,
        y: Any,
        alpha: float,
        q: float,
        *,
        empty_before_fallback: Optional[bool] = None,
        estimated_cost_bits: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Validate and commit a single completed oracle query to the ledger."""
        sid = _normalize_sample_id(sample_id)
        if sid in self._seen_ids:
            raise ValueError(f"duplicate query for sample_id={sid!r}")
        if len(self._seen_ids) + 1 > self.pool_size:
            raise ValueError(
                f"query count would exceed pool_size ({self.pool_size})"
            )

        rec = make_query_record(
            sample_id=sid,
            round_id=round_id,
            phase=phase,
            mask=mask,
            y=y,
            alpha=alpha,
            q=q,
            method=self.method,
            seed=self.seed,
            run_id=self.run_id,
            empty_before_fallback=empty_before_fallback,
            estimated_cost_bits=estimated_cost_bits,
        )
        if rec["num_classes"] != self.num_classes:
            raise ValueError(
                f"num_classes mismatch: expected {self.num_classes}, got {rec['num_classes']}"
            )

        self.records.append(rec)
        self._seen_ids.add(sid)
        self._cumulative_cost_bits = self.cumulative_cost_bits

        if self.query_log_path is not None:
            with self.query_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, sort_keys=False) + "\n")
                fh.flush()

        return rec

    def summarize_round(
        self,
        round_id: int,
        *,
        accuracy: Optional[float] = None,
        alpha: float = 0.0,
        quantile: float = 1.0,
        shortlist_size: Optional[int] = None,
        runtime_sec: Optional[float] = None,
        extra_metrics: Optional[Dict[str, Any]] = None,
        write_csv: bool = True,
    ) -> Dict[str, Any]:
        """Compute round summary from ledger, verify consistency, and optionally write CSV."""
        cost_summary = summarize_cost(
            self.records, N=self.pool_size, C=self.num_classes, round_id=round_id
        )
        row: Dict[str, Any] = {
            "method": self.method,
            "seed": self.seed,
            "pool_size": self.pool_size,
            "pool_remaining": self.pool_size - cost_summary["num_labeled"],
            "accuracy": float(accuracy) if accuracy is not None else None,
            "alpha": float(alpha),
            "quantile": float(quantile),
            "shortlist_size": (
                int(shortlist_size) if shortlist_size is not None else None
            ),
            "runtime_sec": float(runtime_sec) if runtime_sec is not None else None,
        }
        row.update(cost_summary)
        if extra_metrics:
            for k, v in extra_metrics.items():
                if k not in row:
                    row[k] = v

        self.round_summaries.append(row)

        if write_csv and self.round_metrics_path is not None:
            self._append_round_csv(row)

        return row

    def _append_round_csv(self, row: Dict[str, Any]) -> None:
        assert self.round_metrics_path is not None
        path = self.round_metrics_path
        extra_cols = [k for k in row.keys() if k not in ROUND_METRICS_COLUMNS]
        fieldnames = list(ROUND_METRICS_COLUMNS) + extra_cols
        file_exists = path.exists() and path.stat().st_size > 0
        if file_exists:
            with path.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.reader(fh)
                existing_header = next(reader, None)
            if existing_header:
                fieldnames = existing_header

        with path.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            if not file_exists:
                writer.writeheader()
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in fieldnames})
            fh.flush()

    def reconcile_totals(
        self,
        expected_cumulative_bits: float,
        expected_num_labeled: int,
        *,
        abs_tol: float = 1e-9,
        rel_tol: float = 1e-9,
    ) -> None:
        """Verify ledger totals match external accumulator and labeled count."""
        actual_bits = self.cumulative_cost_bits
        if self.num_labeled != expected_num_labeled:
            raise AssertionError(
                f"labeled count mismatch: ledger={self.num_labeled} vs expected={expected_num_labeled}"
            )
        if not math.isclose(
            actual_bits, expected_cumulative_bits, abs_tol=abs_tol, rel_tol=rel_tol
        ):
            raise AssertionError(
                f"cumulative cost mismatch: ledger={actual_bits:.12f} vs expected={expected_cumulative_bits:.12f}"
            )
        # Re-verify against query_log.jsonl on disk if present
        if self.query_log_path is not None and self.query_log_path.exists():
            disk_records = load_query_log(self.query_log_path)
            if len(disk_records) != len(self.records):
                raise AssertionError(
                    f"disk ledger length mismatch: disk={len(disk_records)} vs memory={len(self.records)}"
                )
            disk_bits = math.fsum(float(r["annotation_cost_bits"]) for r in disk_records)
            if not math.isclose(disk_bits, actual_bits, abs_tol=abs_tol, rel_tol=rel_tol):
                raise AssertionError(
                    f"disk ledger cost mismatch: disk={disk_bits:.12f} vs memory={actual_bits:.12f}"
                )

    def write_summary(self, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Write run-level summary.json."""
        last_round = self.round_summaries[-1] if self.round_summaries else None
        summary: Dict[str, Any] = {
            "method": self.method,
            "seed": self.seed,
            "run_id": self.run_id,
            "pool_size": self.pool_size,
            "full_dataset_size": self.full_dataset_size,
            "num_classes": self.num_classes,
            "num_rounds_logged": len(self.round_summaries),
            "num_labeled": self.num_labeled,
            "cumulative_cost_bits": self.cumulative_cost_bits,
            "full_cq_cost_bits": self.pool_size * math.log2(self.num_classes),
            "relative_labeling_cost_pct": (
                100.0
                * self.cumulative_cost_bits
                / (self.pool_size * math.log2(self.num_classes))
            ),
            "final_round": last_round,
        }
        if extra:
            summary.update(extra)
        if self.summary_path is not None:
            self.summary_path.write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
        return summary

    @classmethod
    def resume_from_dir(
        cls,
        output_dir: Path,
        pool_size: int,
        num_classes: int,
        *,
        method: str = "dropquery+csq_mean",
        seed: int = 1,
        run_id: Optional[str] = None,
        full_dataset_size: Optional[int] = None,
    ) -> "CostLedger":
        """Restore a CostLedger from existing query_log.jsonl without double-charging."""
        ledger = cls(
            pool_size=pool_size,
            num_classes=num_classes,
            output_dir=output_dir,
            method=method,
            seed=seed,
            run_id=run_id,
            full_dataset_size=full_dataset_size,
        )
        log_path = ledger.query_log_path
        if log_path is not None and log_path.exists():
            loaded = load_query_log(log_path)
            for rec in loaded:
                sid = _normalize_sample_id(rec["sample_id"])
                if sid in ledger._seen_ids:
                    raise ValueError(
                        f"corrupt query_log.jsonl: duplicate sample_id={sid!r}"
                    )
                if rec["num_classes"] != num_classes:
                    raise ValueError(
                        f"corrupt query_log.jsonl: class count mismatch ({rec['num_classes']} != {num_classes})"
                    )
                # Recompute realized cost independently from logged candidate_class_ids
                mask = np.zeros(num_classes, dtype=np.bool_)
                mask[rec["candidate_class_ids"]] = True
                expected_cost = float(
                    actual_cost(mask[None, :], np.asarray([rec["true_label"]], dtype=np.int64))[0]
                )
                if not math.isclose(
                    expected_cost,
                    float(rec["annotation_cost_bits"]),
                    abs_tol=1e-9,
                    rel_tol=1e-9,
                ):
                    raise ValueError(
                        f"corrupt query_log.jsonl: cost mismatch for sample_id={sid!r}"
                    )
                ledger.records.append(rec)
                ledger._seen_ids.add(sid)
            if len(ledger.records) > pool_size:
                raise ValueError(
                    f"corrupt query_log.jsonl: {len(ledger.records)} records > pool_size={pool_size}"
                )
            ledger._cumulative_cost_bits = ledger.cumulative_cost_bits
        return ledger


def load_query_log(path: Path) -> List[Dict[str, Any]]:
    """Load all JSONL query records from disk."""
    records: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def compute_aulc(
    costs: Sequence[float],
    accuracies: Sequence[float],
    cost_range: Optional[Tuple[float, float]] = None,
) -> float:
    """Compute normalized Area Under the Learning Curve over a common cost range.

    Uses piecewise-linear interpolation with NO extrapolation outside [min(costs), max(costs)].
    """
    c = np.asarray(costs, dtype=np.float64)
    a = np.asarray(accuracies, dtype=np.float64)
    if c.ndim != 1 or a.ndim != 1 or len(c) != len(a) or len(c) < 2:
        raise ValueError("costs and accuracies must be 1D sequences of equal length >= 2")
    order = np.argsort(c)
    c = c[order]
    a = a[order]
    if np.any(np.diff(c) < 0):
        raise ValueError("costs must be non-decreasing")

    lo = float(c[0]) if cost_range is None else float(cost_range[0])
    hi = float(c[-1]) if cost_range is None else float(cost_range[1])
    if hi <= lo:
        raise ValueError(f"invalid cost range [{lo}, {hi}]")
    if lo < float(c[0]) - 1e-12 or hi > float(c[-1]) + 1e-12:
        raise ValueError(
            f"cost_range [{lo}, {hi}] extends outside observed [{c[0]}, {c[-1]}]; "
            "extrapolation is disallowed"
        )

    interior = (c > lo) & (c < hi)
    xs = np.concatenate([[lo], c[interior], [hi]])
    ys = np.interp(xs, c, a)
    area = float(np.trapz(ys, xs))
    return area / (hi - lo)

