"""Unit tests for Candidate Set Query (CSQ) math, quantiles, fallback, and alpha search."""

from __future__ import annotations

import math
import unittest

import numpy as np

from ALFM.src.query.csq import DEFAULT_ALPHA_GRID
from ALFM.src.query.csq import actual_cost
from ALFM.src.query.csq import candidate_mask
from ALFM.src.query.csq import candidate_mask_with_audit
from ALFM.src.query.csq import compute_calibration_size
from ALFM.src.query.csq import conformal_q
from ALFM.src.query.csq import cost_aware_acquisition_score
from ALFM.src.query.csq import estimate_expected_cost
from ALFM.src.query.csq import fit_csq


class TestCSQCore(unittest.TestCase):
    def test_alpha_zero_or_q_one_returns_full_cq(self) -> None:
        p = np.array([[0.7, 0.2, 0.05, 0.05], [0.1, 0.6, 0.2, 0.1]])
        y = np.array([0, 1])
        self.assertEqual(conformal_q(p, y, alpha=0.0), 1.0)
        mask, empty = candidate_mask_with_audit(p, 1.0)
        self.assertTrue(np.all(mask))
        self.assertFalse(np.any(empty))
        costs = actual_cost(mask, y)
        np.testing.assert_allclose(costs, [math.log2(4), math.log2(4)], rtol=1e-12)

    def test_empty_candidate_set_falls_back_to_top1_smallest_id_on_tie(self) -> None:
        # Tie between class 1 and class 3 at 0.30, threshold tau=0.50 (q=0.50)
        p = np.array([[0.20, 0.30, 0.20, 0.30]])
        mask, empty = candidate_mask_with_audit(p, q=0.50)
        self.assertTrue(bool(empty[0]))
        self.assertEqual(mask.sum(), 1)
        self.assertTrue(bool(mask[0, 1]))  # smallest class ID wins tie

    def test_worked_example_sec6(self) -> None:
        # Sec. 6 example: C=5, cal scores [0.20, 0.40, 0.60, 0.75, 0.90], alpha=0.4 -> q=0.60
        scores = np.array([0.20, 0.40, 0.60, 0.75, 0.90])
        p_cal = np.full((5, 5), 0.0)
        y_cal = np.zeros(5, dtype=np.int64)
        for i, s in enumerate(scores):
            p_true = 1.0 - s
            p_cal[i, 0] = p_true
            p_cal[i, 1:] = (1.0 - p_true) / 4.0

        q = conformal_q(p_cal, y_cal, alpha=0.4, mode="empirical")
        self.assertAlmostEqual(q, 0.60, places=12)

        # Mean vector [0.2833, 0.3000, 0.2667, 0.1000, 0.0500] -> none >= 0.40 -> fallback {B} (idx 1)
        p_mean = np.array([[0.2833, 0.3000, 0.2667, 0.1000, 0.0500]])
        mask, empty = candidate_mask_with_audit(p_mean, q)
        self.assertTrue(bool(empty[0]))
        self.assertEqual(np.flatnonzero(mask[0]).tolist(), [1])

        # Hit (B=1): log2(2) = 1.0; Miss (C=2): 1 + log2(4) = 3.0
        self.assertAlmostEqual(float(actual_cost(mask, np.array([1]))[0]), 1.0, places=12)
        self.assertAlmostEqual(float(actual_cost(mask, np.array([2]))[0]), 3.0, places=12)

    def test_actual_cost_c100_cases(self) -> None:
        C = 100
        # CQ k=100
        m_cq = np.ones((1, C), dtype=np.bool_)
        self.assertAlmostEqual(
            float(actual_cost(m_cq, np.array([0]))[0]), math.log2(100), places=10
        )
        # CSQ k=1 hit / miss
        m_k1 = np.zeros((1, C), dtype=np.bool_)
        m_k1[0, 3] = True
        self.assertAlmostEqual(float(actual_cost(m_k1, np.array([3]))[0]), 1.0, places=10)
        self.assertAlmostEqual(
            float(actual_cost(m_k1, np.array([5]))[0]), 1.0 + math.log2(99), places=10
        )
        # CSQ k=4 hit / miss
        m_k4 = np.zeros((1, C), dtype=np.bool_)
        m_k4[0, :4] = True
        self.assertAlmostEqual(
            float(actual_cost(m_k4, np.array([2]))[0]), math.log2(5), places=10
        )
        self.assertAlmostEqual(
            float(actual_cost(m_k4, np.array([50]))[0]),
            math.log2(5) + math.log2(96),
            places=10,
        )
        # CSQ k=99 miss -> log2(100) + log2(1) == log2(100), no log2(0) error
        m_k99 = np.ones((1, C), dtype=np.bool_)
        m_k99[0, 99] = False
        self.assertAlmostEqual(
            float(actual_cost(m_k99, np.array([99]))[0]), math.log2(100), places=10
        )

    def test_score_tie_at_quantile_keeps_all_tied_classes(self) -> None:
        p = np.array([[0.4, 0.4, 0.2]])
        # q = 0.6 -> 1 - 0.4 == 0.6 <= 0.6 for both classes 0 and 1
        mask = candidate_mask(p, q=0.6)
        self.assertEqual(np.flatnonzero(mask[0]).tolist(), [0, 1])

    def test_calibration_below_min_size_falls_back_to_cq(self) -> None:
        p_cal = np.eye(5, dtype=np.float64)
        y_cal = np.arange(5, dtype=np.int64)
        alpha, q = fit_csq(p_cal, y_cal, DEFAULT_ALPHA_GRID, min_cal=20)
        self.assertEqual(alpha, 0.0)
        self.assertEqual(q, 1.0)

    def test_fit_csq_selects_nonzero_alpha_when_confident(self) -> None:
        # 25 calibration samples, 20 classes: 23 confident correct (p=0.9), 2 wrong (p=0.05)
        C = 20
        n = 25
        p_cal = np.full((n, C), 0.1 / (C - 1), dtype=np.float64)
        y_cal = np.arange(n) % C
        for i in range(n):
            if i < 23:
                p_cal[i, :] = 0.1 / (C - 1)
                p_cal[i, y_cal[i]] = 0.9
            else:
                p_cal[i, :] = 0.05
                p_cal[i, (y_cal[i] + 1) % C] = 0.95 - 0.05 * (C - 1) + 0.05
                # Normalize cleanly
                p_cal[i, :] = np.full(C, 0.01)
                p_cal[i, (y_cal[i] + 1) % C] = 1.0 - 0.01 * (C - 1)
        alpha, q = fit_csq(p_cal, y_cal, DEFAULT_ALPHA_GRID, min_cal=20)
        self.assertGreater(alpha, 0.0)
        self.assertLess(q, 1.0)
        mask = candidate_mask(p_cal, q)
        self.assertLess(float(actual_cost(mask, y_cal).mean()), math.log2(C))

    def test_finite_sample_quantile_mode(self) -> None:
        # n=10, alpha=0.05 -> ceil(11 * 0.95) = 11 > 10 -> q=1.0
        p = np.full((10, 4), 0.1)
        p[:, 0] = 0.7
        y = np.zeros(10, dtype=np.int64)
        q_emp = conformal_q(p, y, alpha=0.05, mode="empirical")
        q_fs = conformal_q(p, y, alpha=0.05, mode="finite_sample")
        self.assertAlmostEqual(q_emp, 0.3, places=12)
        self.assertEqual(q_fs, 1.0)

    def test_expected_cost_and_cost_aware_score(self) -> None:
        p = np.array([[0.8, 0.1, 0.05, 0.05], [0.25, 0.25, 0.25, 0.25]])
        est = estimate_expected_cost(p, q_prev=0.3, alpha_prev=0.1)
        # Row 0: k=1 -> log2(2) + 0.1 * log2(3)
        self.assertAlmostEqual(est[0], 1.0 + 0.1 * math.log2(3), places=10)
        # Row 1: empty -> fallback top-1 -> k=1 -> same formula
        self.assertAlmostEqual(est[1], 1.0 + 0.1 * math.log2(3), places=10)

        scores = cost_aware_acquisition_score(np.array([2 / 3, 1.0]), est, beta=0.3)
        self.assertGreater(scores[1], scores[0])

    def test_calibration_size_rule(self) -> None:
        self.assertEqual(compute_calibration_size(100, 0.20, 20), 20)
        self.assertEqual(compute_calibration_size(25, 0.20, 20), 20)
        self.assertEqual(compute_calibration_size(20, 0.20, 20), 0)  # b-1=19 < 20 -> CQ
        self.assertEqual(compute_calibration_size(1, 0.20, 1), 0)


if __name__ == "__main__":
    unittest.main()

