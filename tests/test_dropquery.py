"""Unit tests for DropQuery MC-mean inference, shortlist, K-means, and cost-aware selection."""

from __future__ import annotations

import unittest

import numpy as np

from ALFM.src.query_strategies.dropquery_core import centroid_init_select
from ALFM.src.query_strategies.dropquery_core import predict_dropquery_mean_numpy
from ALFM.src.query_strategies.dropquery_core import select_dropquery_batch
from ALFM.src.query_strategies.dropquery_core import select_dropquery_cost_batch


class TestDropQueryCore(unittest.TestCase):
    def test_disagreement_count_and_shortlist(self) -> None:
        # Clean predicts A (0); dropout passes disagree on sample 0 -> count=2 shortlisted
        # Verify exact Sec. 3.2/3.4 shortlist logic
        pool_ids = [10, 20, 30, 40]
        embs = np.array(
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32
        )
        counts = np.array([2, 0, 3, 1], dtype=np.int64)
        selected, raw_shortlist = select_dropquery_batch(
            pool_ids, embs, counts, budget=2, mc_passes=3, shortlist_min_disagreement=2, seed=42
        )
        self.assertEqual(raw_shortlist, 2)
        self.assertEqual(set(selected), {10, 30})

    def test_dropout_rate_zero_gives_zero_disagreement_and_clean_mean(self) -> None:
        rng = np.random.default_rng(7)
        W = rng.standard_normal((5, 8))
        b = rng.standard_normal(5)
        z = rng.standard_normal((20, 8))

        count, p_mean, p0 = predict_dropquery_mean_numpy(
            W, b, z, M=3, rho=0.0, rng=np.random.default_rng(1)
        )
        self.assertTrue(np.all(count == 0))
        self.assertEqual(p_mean.shape, (20, 5))
        np.testing.assert_allclose(p_mean, p0, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(p_mean.sum(axis=1), 1.0, atol=1e-12)

    def test_mean_probability_excludes_p0_and_sums_to_one(self) -> None:
        rng = np.random.default_rng(123)
        W = rng.standard_normal((6, 12)) * 2.0
        b = np.zeros(6)
        z = rng.standard_normal((30, 12))

        count, p_mean, p0 = predict_dropquery_mean_numpy(
            W, b, z, M=3, rho=0.75, rng=np.random.default_rng(99), chunk_size=7
        )
        self.assertEqual(p_mean.shape, (30, 6))
        self.assertEqual(count.shape, (30,))
        np.testing.assert_allclose(p_mean.sum(axis=1), 1.0, atol=1e-10)
        self.assertTrue(np.all(p_mean >= 0.0))
        self.assertTrue(np.all((count >= 0) & (count <= 3)))
        # With high dropout (0.75) and strong weights, p_mean differs from p0
        self.assertGreater(float(np.max(np.abs(p_mean - p0))), 1e-3)

    def test_shortlist_smaller_than_budget_supplements_deterministically(self) -> None:
        pool_ids = list(range(100, 110))
        embs = np.arange(20, dtype=np.float32).reshape(10, 2)
        # Only 2 items have count >= 2, but budget=5
        counts = np.array([3, 2, 1, 1, 1, 0, 0, 0, 0, 0], dtype=np.int64)
        sel1, raw1 = select_dropquery_batch(
            pool_ids, embs, counts, budget=5, mc_passes=3, shortlist_min_disagreement=2, seed=11
        )
        sel2, raw2 = select_dropquery_batch(
            pool_ids, embs, counts, budget=5, mc_passes=3, shortlist_min_disagreement=2, seed=11
        )
        self.assertEqual(raw1, 2)
        self.assertEqual(len(sel1), 5)
        self.assertEqual(len(set(sel1)), 5)
        # Top disagreement points (100, 101) and count=1 points (102, 103, 104) must be picked
        self.assertEqual(set(sel1), {100, 101, 102, 103, 104})
        self.assertEqual(sel1, sel2)

    def test_pool_smaller_than_budget_queries_entire_pool_unique(self) -> None:
        pool_ids = ["a", "b", "c"]
        embs = np.ones((3, 4), dtype=np.float32)  # duplicate embeddings edge case
        counts = np.array([2, 0, 1], dtype=np.int64)
        sel, _ = select_dropquery_batch(
            pool_ids, embs, counts, budget=10, mc_passes=3, seed=5
        )
        self.assertEqual(len(sel), 3)
        self.assertEqual(set(sel), {"a", "b", "c"})

    def test_duplicate_embeddings_never_produce_duplicate_ids(self) -> None:
        pool_ids = list(range(20))
        embs = np.zeros((20, 4), dtype=np.float32)  # all identical -> empty clusters possible
        counts = np.full(20, 3, dtype=np.int64)
        sel, raw = select_dropquery_batch(
            pool_ids, embs, counts, budget=6, mc_passes=3, seed=17, backend="numpy"
        )
        self.assertEqual(raw, 20)
        self.assertEqual(len(sel), 6)
        self.assertEqual(len(set(sel)), 6)

    def test_centroid_init_select_unique_and_deterministic(self) -> None:
        rng = np.random.default_rng(0)
        embs = rng.standard_normal((50, 8)).astype(np.float32)
        ids = [f"s_{i}" for i in range(50)]
        a1 = centroid_init_select(embs, ids, budget_init=10, seed=42)
        a2 = centroid_init_select(embs, ids, budget_init=10, seed=42)
        self.assertEqual(len(a1), 10)
        self.assertEqual(len(set(a1)), 10)
        self.assertEqual(a1, a2)

    def test_cost_aware_dropquery_prefers_lower_estimated_cost_in_cluster(self) -> None:
        # Single cluster (budget=1), two very close embeddings with same disagreement
        # Sample 0 has confident p_mean (k=1, low expected cost), sample 1 has flat p_mean (k=4, high cost)
        pool_ids = [0, 1]
        embs = np.array([[0.0, 0.0], [0.001, 0.0]], dtype=np.float32)
        counts = np.array([2, 2], dtype=np.int64)
        p_mean = np.array(
            [[0.91, 0.03, 0.03, 0.03], [0.25, 0.25, 0.25, 0.25]], dtype=np.float64
        )
        # Note: with q_prev=0.80, sample 0 has k=1 (1-0.91=0.09<=0.80), sample 1 has k=4 (1-0.25=0.75<=0.80)
        sel, _, est = select_dropquery_cost_batch(
            pool_ids,
            embs,
            counts,
            p_mean,
            budget=1,
            q_prev=0.80,
            alpha_prev=0.10,
            mc_passes=3,
            beta=0.3,
            top_k_per_cluster=5,
            seed=1,
        )
        self.assertEqual(sel, [0])
        self.assertLess(est[0], est[1])


if __name__ == "__main__":
    unittest.main()

