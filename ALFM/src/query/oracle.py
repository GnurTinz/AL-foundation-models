"""Two-step CSQ / CQ Oracle simulator with strict ground-truth encapsulation."""

from __future__ import annotations

from typing import Any
from typing import Dict
from typing import Mapping
from typing import Optional
from typing import Sequence
from typing import Set
from typing import Tuple
from typing import Union

import numpy as np
from numpy.typing import ArrayLike

from ALFM.src.evaluation.cost_metrics import CostLedger
from ALFM.src.evaluation.cost_metrics import SampleID
from ALFM.src.evaluation.cost_metrics import make_query_record
from ALFM.src.query.csq import actual_cost


class OracleSimulator:
    """Perfect oracle simulator for Conventional Query (CQ) and two-step CSQ.

    Ground-truth labels are encapsulated inside `_labels` and only accessed at
    query time AFTER the candidate mask has been finalized. Every sample can be
    queried at most once, preventing double-charging or leakage.
    """

    def __init__(
        self,
        labels: Union[Mapping[SampleID, int], Sequence[int], np.ndarray],
        num_classes: int,
        ledger: Optional[CostLedger] = None,
        *,
        pre_queried_ids: Optional[Set[SampleID]] = None,
    ) -> None:
        if num_classes < 2:
            raise ValueError("num_classes must be >= 2")
        self.num_classes = int(num_classes)
        if isinstance(labels, Mapping):
            self._labels: Dict[SampleID, int] = {
                k: int(v) for k, v in labels.items()
            }
        else:
            arr = np.asarray(labels)
            if arr.ndim != 1:
                raise ValueError("sequence labels must be 1D")
            self._labels = {int(i): int(v) for i, v in enumerate(arr)}

        self.ledger = ledger
        self._queried_ids: Set[SampleID] = set(pre_queried_ids or ())
        if self.ledger is not None:
            self._queried_ids.update(self.ledger.seen_ids)
        self.num_calls: int = 0

    @property
    def queried_ids(self) -> Set[SampleID]:
        return set(self._queried_ids)

    def all_classes_mask(self) -> np.ndarray:
        return np.ones(self.num_classes, dtype=np.bool_)

    def query(
        self,
        sample_id: SampleID,
        mask: ArrayLike,
        *,
        round_id: int,
        phase: str,
        alpha: float = 0.0,
        q: float = 1.0,
        empty_before_fallback: Optional[bool] = None,
        estimated_cost_bits: Optional[float] = None,
    ) -> Tuple[int, float, Dict[str, Any]]:
        """Execute a CQ or two-step CSQ query and return (true_label, cost_bits, record).

        The candidate mask must be finalized BEFORE calling this method.
        """
        mask_arr = np.asarray(mask)
        if mask_arr.ndim != 1 or mask_arr.dtype != np.bool_:
            raise ValueError("candidate mask must be 1D boolean [C]")
        if len(mask_arr) != self.num_classes:
            raise ValueError(
                f"mask length {len(mask_arr)} != num_classes {self.num_classes}"
            )
        if int(mask_arr.sum()) < 1:
            raise ValueError("empty candidate set: apply fallback before querying")

        sid: SampleID = (
            int(sample_id) if isinstance(sample_id, np.integer) else sample_id
        )
        if sid in self._queried_ids:
            raise ValueError(f"sample_id={sid!r} has already been queried")
        if sid not in self._labels:
            raise KeyError(f"sample_id={sid!r} not found in oracle ground-truth store")

        # Only now access ground truth after mask validation
        y_true = self._labels[sid]

        if self.ledger is not None:
            record = self.ledger.record_query(
                sample_id=sid,
                round_id=round_id,
                phase=phase,
                mask=mask_arr,
                y=y_true,
                alpha=alpha,
                q=q,
                empty_before_fallback=empty_before_fallback,
                estimated_cost_bits=estimated_cost_bits,
            )
            cost_bits = float(record["annotation_cost_bits"])
        else:
            record = make_query_record(
                sample_id=sid,
                round_id=round_id,
                phase=phase,
                mask=mask_arr,
                y=y_true,
                alpha=alpha,
                q=q,
                empty_before_fallback=empty_before_fallback,
                estimated_cost_bits=estimated_cost_bits,
            )
            cost_bits = float(
                actual_cost(mask_arr[None, :], np.asarray([y_true], dtype=np.int64))[0]
            )

        self._queried_ids.add(sid)
        self.num_calls += 1
        return y_true, cost_bits, record

