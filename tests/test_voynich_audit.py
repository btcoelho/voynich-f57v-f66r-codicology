import os
import random
import sys
import unittest
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import exp_m23c_q10_cluster_robust as m23c
import exp_m24c_q11_cluster_robust as m24c


class TestVoynichAudit(unittest.TestCase):
    def test_clean_word(self):
        self.assertEqual(m23c.clean_word("qokeedy"), "qokeedy")
        self.assertEqual(m23c.clean_word("[o:a]keedy{*}-"), "okeedy")
        self.assertEqual(m23c.clean_word("<!comment>"), "comment")

    def test_zl_parser_counts_and_inventories(self):
        zl_path = os.path.join(ROOT, "data", "ZL3b-n.txt")
        self.assertTrue(os.path.exists(zl_path))
        self.assertEqual(
            m23c.sha256_file(zl_path),
            "bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc",
        )
        headers, folios, folio_order = m23c.parse_zl(zl_path)
        s_paras = []
        all_prose, all_rings = [], []
        for fol in folio_order:
            if fol not in folios:
                continue
            hdr = headers.get(fol, {})
            q, h, sec = hdr.get("Q", ""), hdr.get("H", ""), hdr.get("I", "")
            if not q or not sec or h not in ("1", "2", "3", "4", "5"):
                continue
            cur = None
            for ln in folios[fol]:
                if ln["lt"].startswith("P"):
                    if ln["is_para_start"] or cur is None:
                        if cur is not None:
                            all_prose.append(cur)
                            if sec == "S":
                                s_paras.append(cur)
                        cur = {"folio": fol, "Q": q, "H": h, "I": sec, "tokens": list(ln["tokens"])}
                    else:
                        cur["tokens"].extend(ln["tokens"])
                else:
                    if cur is not None:
                        all_prose.append(cur)
                        if sec == "S":
                            s_paras.append(cur)
                        cur = None
                    if ln["lt"] in ("Cc", "Cr"):
                        all_rings.append({"folio": fol, "I": sec, "tokens": ln["tokens"]})
            if cur is not None:
                all_prose.append(cur)
                if sec == "S":
                    s_paras.append(cur)

        self.assertEqual(len(s_paras), 279)
        self.assertEqual(sum(1 for p in s_paras if p["Q"] == "H"), 7)
        self.assertEqual(sum(1 for p in s_paras if p["Q"] == "T"), 272)
        self.assertTrue(all(p["H"] == "3" for p in s_paras))

        counts = Counter(t for p in all_prose for t in p["tokens"])
        secs = {}
        for p in all_prose:
            for t in p["tokens"]:
                secs.setdefault(t, set()).add(p["I"])
        rz = {t for r in all_rings if r["I"] == "Z" for t in r["tokens"] if 1 <= counts.get(t, 0) <= 15}
        rz_clean = {t for t in rz if len(secs[t]) <= 2}
        self.assertEqual(len(rz), 204)
        self.assertEqual(len(rz_clean), 127)

    def test_bh_fdr_monotonicity(self):
        pvals = [0.001, 0.04, 0.03, 0.5]
        qvals = m23c.bh_fdr(pvals)
        self.assertEqual(qvals[0], 0.004)
        self.assertLessEqual(qvals[2], qvals[1])
        self.assertEqual(qvals[3], 0.5)

    def test_null_sampling_without_replacement_and_exclusion(self):
        pool = {("f1", "s"): ["a", "b", "c", "d", "e", "f"]}
        inv = {"a", "b"}
        hmap = Counter({"a": 3, "b": 3, "c": 0, "d": 0, "e": 0, "f": 0})
        res = m23c.run_null_test(
            {"a", "b", "c", "d", "e"},
            hmap,
            pool,
            lambda t: ("f1", "s"),
            random.Random(42),
            perms=100,
            exclude_inv=True,
        )
        self.assertEqual(res["status"], "INSUFFICIENT_CANDIDATES")

        res_ok = m23c.run_null_test(
            {"a", "b", "c", "d", "e"} if False else inv | {"x", "y", "z"},
            hmap,
            {("f1", "s"): ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "x", "y", "z"]},
            lambda t: ("f1", "s"),
            random.Random(42),
            perms=200,
            exclude_inv=True,
        )
        self.assertEqual(res_ok["status"], "OK")
        self.assertEqual(res_ok["exp"], 0.0)

    def test_hungarian_min_cost(self):
        cost = [[1.0, 10.0, 10.0], [10.0, 2.0, 10.0]]
        assign = m24c.hungarian_min_cost(cost)
        self.assertEqual(assign, [0, 1])

    def test_cluster_glms_converge(self):
        X = [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]]
        y_bin = [0, 0, 1, 0, 1, 1]
        y_cnt = [1, 0, 2, 3, 2, 4]
        off = [3.0] * 6
        cl = ["f1", "f1", "f2", "f3", "f3", "f4"]
        res_l = m24c.fit_logistic_cluster(X, y_bin, ["int", "x"], cl)
        res_p = m24c.fit_poisson_cluster(X, y_cnt, off, ["int", "x"], cl)
        res_n = m24c.fit_nb2_cluster(X, y_cnt, off, ["int", "x"], cl)
        self.assertTrue(res_l["converged"])
        self.assertTrue(res_p["converged"])
        self.assertGreater(res_n["params"]["x"]["IRR"], 1.0)


if __name__ == "__main__":
    unittest.main()
