import unittest

from scripts.exp_m23b_q10_corrected_matched_null_audit import (
    benjamini_hochberg, length_bin, matched_null_test,
)


class M23BCorrectedNullTests(unittest.TestCase):
    def test_length_bins(self):
        self.assertEqual(length_bin("abcd"), "s")
        self.assertEqual(length_bin("abcde"), "m")
        self.assertEqual(length_bin("abcdefg"), "l")

    def test_bh_monotonic_and_original_order(self):
        q = benjamini_hochberg([0.04, 0.001, 0.03, None])
        self.assertEqual(q[3], None)
        self.assertAlmostEqual(q[1], 0.003)
        self.assertLessEqual(q[2], q[0])

    def test_sampler_preserves_stratum_size_without_replacement(self):
        counts = {f"a{i}": 1 for i in range(10)}
        inventory = {"a0", "a1", "a2", "a3", "a4"}
        pool = {("f1", "s"): [f"a{i}" for i in range(10)] + [f"b{i}" for i in range(10)]}
        paragraphs = [{"vocab": {"a0", "a1", "a2", "a3", "a4"}}]
        result = matched_null_test(inventory, paragraphs, counts, pool, permutations=1000, seed=7)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["n_inventory_tokens"], 5)
        self.assertEqual(result["sampling"], "without_replacement_within_frequency_length_strata_excluding_observed_inventory")
        self.assertGreaterEqual(result["p_enrichment"], 1 / 1001)

    def test_insufficient_control_pool_fails_closed(self):
        counts = {f"a{i}": 1 for i in range(5)}
        inventory = set(counts)
        pool = {("f1", "s"): list(inventory)}
        result = matched_null_test(inventory, [{"vocab": set()}], counts, pool, permutations=1000)
        self.assertEqual(result["status"], "not_tested")
        self.assertEqual(result["reason"], "insufficient_without_replacement_candidates")


if __name__ == "__main__":
    unittest.main()
