"""Unit tests for CSQ Eq. (1) & Sec. 4.1 cost metrics, ledger, and resume safety."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ALFM.src.evaluation.cost_metrics import CostLedger
from ALFM.src.evaluation.cost_metrics import compute_aulc
from ALFM.src.evaluation.cost_metrics import make_query_record
from ALFM.src.evaluation.cost_metrics import summarize_cost


class TestCostMetrics(unittest.TestCase):
    def test_per_sample_records_exact_values(self) -> None:
        C = 100
        # CQ k=100
        m_cq = np.ones(C, dtype=np.bool_)
        rec_cq = make_query_record(0, 0, "initial", m_cq, 7, alpha=0.0, q=1.0)
        self.assertAlmostEqual(rec_cq["annotation_cost_bits"], 6.6438561898, places=9)
        self.assertFalse(rec_cq["followup_required"])
        self.assertEqual(rec_cq["query_type"], "cq")

        # CSQ k=1 hit
        m_k1 = np.zeros(C, dtype=np.bool_)
        m_k1[5] = True
        rec_k1_hit = make_query_record(1, 1, "main", m_k1, 5, alpha=0.1, q=0.2)
        self.assertAlmostEqual(rec_k1_hit["annotation_cost_bits"], 1.0, places=10)
        self.assertFalse(rec_k1_hit["followup_required"])

        # CSQ k=1 miss
        rec_k1_miss = make_query_record(2, 1, "main", m_k1, 6, alpha=0.1, q=0.2)
        self.assertAlmostEqual(rec_k1_miss["annotation_cost_bits"], 7.6293566201, places=9)
        self.assertTrue(rec_k1_miss["followup_required"])

        # CSQ k=4 hit & miss
        m_k4 = np.zeros(C, dtype=np.bool_)
        m_k4[:4] = True
        rec_k4_hit = make_query_record(3, 1, "calibration", m_k4, 2, alpha=0.1, q=0.3)
        rec_k4_miss = make_query_record(4, 1, "main", m_k4, 50, alpha=0.1, q=0.3)
        self.assertAlmostEqual(rec_k4_hit["annotation_cost_bits"], 2.3219280949, places=9)
        self.assertAlmostEqual(rec_k4_miss["annotation_cost_bits"], 8.9068905956, places=9)

        # CSQ k=99 miss
        m_k99 = np.ones(C, dtype=np.bool_)
        m_k99[99] = False
        rec_k99_miss = make_query_record(5, 1, "main", m_k99, 99, alpha=0.05, q=0.9)
        self.assertAlmostEqual(rec_k99_miss["annotation_cost_bits"], 6.6438561898, places=9)
        self.assertTrue(rec_k99_miss["followup_required"])
        self.assertEqual(rec_k99_miss["followup_cost_bits"], 0.0)

    def test_quantitative_fixture_sec82(self) -> None:
        # C=100, N=50000, 1 initial CQ, round 1: 1 calibration hit (k=4) + 1 main miss (k=4)
        C = 100
        N = 50000
        m_cq = np.ones(C, dtype=np.bool_)
        m_k4 = np.zeros(C, dtype=np.bool_)
        m_k4[:4] = True

        records = [
            make_query_record(10, 0, "initial", m_cq, 0, alpha=0.0, q=1.0),
            make_query_record(20, 1, "calibration", m_k4, 1, alpha=0.1, q=0.4),
            make_query_record(30, 1, "main", m_k4, 99, alpha=0.2, q=0.3),
        ]

        s1 = summarize_cost(records, N=N, C=C, round_id=1)
        self.assertAlmostEqual(s1["round_cost_bits"], 11.2288186905, places=8)
        self.assertAlmostEqual(s1["cumulative_cost_bits"], 17.8726748803, places=8)
        self.assertEqual(s1["num_labeled"], 3)
        self.assertAlmostEqual(s1["relative_labeling_cost_pct"], 0.00538021, places=6)
        self.assertAlmostEqual(s1["saving_vs_cq_pct"], 10.329813, places=5)

    def test_rejects_empty_mask_invalid_label_and_duplicate_id(self) -> None:
        C = 10
        ledger = CostLedger(pool_size=50, num_classes=C)
        empty_mask = np.zeros(C, dtype=np.bool_)
        valid_mask = np.ones(C, dtype=np.bool_)

        with self.assertRaises(ValueError):
            ledger.record_query(0, 0, "initial", empty_mask, 0, 0.0, 1.0)
        with self.assertRaises(ValueError):
            ledger.record_query(0, 0, "initial", valid_mask, -1, 0.0, 1.0)
        with self.assertRaises(ValueError):
            ledger.record_query(0, 0, "initial", valid_mask, C, 0.0, 1.0)
        with self.assertRaises(ValueError):
            ledger.record_query(0, 0, "initial", valid_mask, True, 0.0, 1.0)
        self.assertEqual(ledger.num_labeled, 0)

        ledger.record_query(0, 0, "initial", valid_mask, 2, 0.0, 1.0)
        with self.assertRaises(ValueError):
            ledger.record_query(0, 1, "main", valid_mask, 2, 0.0, 1.0)
        self.assertEqual(ledger.num_labeled, 1)

    def test_empty_ledger_all_cq_and_negative_saving_unclamped(self) -> None:
        C = 100
        N = 1000
        # No labeled samples
        s_empty = summarize_cost([], N=N, C=C, round_id=0)
        self.assertEqual(s_empty["cumulative_cost_bits"], 0.0)
        self.assertEqual(s_empty["relative_labeling_cost_pct"], 0.0)
        self.assertIsNone(s_empty["saving_vs_cq_pct"])
        self.assertIsNone(s_empty["mean_cost_per_label_bits"])

        # All queries CQ -> saving == 0
        m_cq = np.ones(C, dtype=np.bool_)
        recs_cq = [
            make_query_record(i, 0, "initial", m_cq, i % C, 0.0, 1.0) for i in range(5)
        ]
        s_cq = summarize_cost(recs_cq, N=N, C=C, round_id=0)
        self.assertAlmostEqual(s_cq["cumulative_cost_bits"], 5 * math.log2(C), places=10)
        self.assertAlmostEqual(s_cq["saving_vs_cq_pct"], 0.0, places=10)

        # Single CSQ miss k=4 -> negative saving, NOT clamped
        m_k4 = np.zeros(C, dtype=np.bool_)
        m_k4[:4] = True
        rec_miss = [make_query_record(99, 1, "main", m_k4, 50, 0.1, 0.3)]
        s_miss = summarize_cost(rec_miss, N=N, C=C, round_id=1)
        self.assertLess(s_miss["saving_vs_cq_pct"], 0.0)

    def test_ledger_resume_without_double_charging_and_string_ids(self) -> None:
        C = 10
        N = 100
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            ledger = CostLedger(pool_size=N, num_classes=C, output_dir=out_dir)
            m_cq = np.ones(C, dtype=np.bool_)
            m_csq = np.zeros(C, dtype=np.bool_)
            m_csq[:2] = True
            ledger.record_query("img_001", 0, "initial", m_cq, 0, 0.0, 1.0)
            ledger.record_query("img_002", 1, "main", m_csq, 1, 0.1, 0.3)
            before_cost = ledger.cumulative_cost_bits
            before_n = ledger.num_labeled

            resumed = CostLedger.resume_from_dir(out_dir, pool_size=N, num_classes=C)
            self.assertEqual(resumed.num_labeled, before_n)
            self.assertAlmostEqual(resumed.cumulative_cost_bits, before_cost, places=12)
            # Duplicate rejected after resume
            with self.assertRaises(ValueError):
                resumed.record_query("img_002", 2, "main", m_csq, 1, 0.1, 0.3)

            # New query appends cleanly
            resumed.record_query("img_003", 2, "main", m_csq, 5, 0.1, 0.3)
            resumed.reconcile_totals(
                before_cost + math.log2(3) + math.log2(8), before_n + 1
            )

    def test_compute_aulc_disallows_extrapolation(self) -> None:
        aulc = compute_aulc([0.0, 10.0, 20.0], [0.2, 0.6, 0.8])
        # Area = 10*(0.2+0.6)/2 + 10*(0.6+0.8)/2 = 4 + 7 = 11 -> normalized 11/20 = 0.55
        self.assertAlmostEqual(aulc, 0.55, places=12)
        with self.assertRaises(ValueError):
            compute_aulc([5.0, 15.0], [0.3, 0.7], cost_range=(0.0, 20.0))


if __name__ == "__main__":
    unittest.main()

