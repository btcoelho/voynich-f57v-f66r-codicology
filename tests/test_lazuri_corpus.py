import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import build_lazuri_corpus as builder
import validate_lazuri_corpus as validator


class TestLazuriCorpus(unittest.TestCase):
    def test_normalization_mkhedruli_to_latin(self):
        self.assertEqual(builder.normalize_lazuri("ლაზური"), "lazuri")
        self.assertEqual(builder.normalize_lazuri("კოჩი"), "koci")

    def test_master_files_and_validation_pass(self):
        val_path = os.path.join(ROOT, "results", "lazuri_corpus_validation.json")
        self.assertTrue(os.path.exists(val_path))
        with open(val_path, "r", encoding="utf-8") as f:
            rep = json.load(f)
        self.assertEqual(rep["status"], "PASS")
        self.assertEqual(rep["duplicate_lemma_pos_count"], 0)
        self.assertEqual(rep["schema_errors"], 0)
        self.assertEqual(rep["unsourced_translation_count"], 0)
        self.assertEqual(rep["non_nfc_count"], 0)
        self.assertEqual(rep["untraced_provenance_count"], 0)

    def test_no_false_independence_inflation(self):
        jsonl_path = os.path.join(ROOT, "data", "lazuri", "dictionary_master.jsonl")
        with open(jsonl_path, "r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        self.assertEqual(len(rows), 3256)
        # All 3 open Wiktionary-derived datasets share 'wiktionary_en'
        for r in rows:
            self.assertEqual(r["independent_source_count"], 1)
            self.assertEqual(r["independence_groups"], ["wiktionary_en"])
            self.assertNotIn("|", r["lemma"])

    def test_null_for_absent_turkish_translations(self):
        jsonl_path = os.path.join(ROOT, "data", "lazuri", "dictionary_master.jsonl")
        with open(jsonl_path, "r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        self.assertTrue(all(r["turkish_translation"] is None for r in rows))

    def test_independent_audit_outputs_exist_and_consistent(self):
        audit_path = os.path.join(ROOT, "results", "lazuri_independent_audit.json")
        self.assertTrue(os.path.exists(audit_path))
        with open(audit_path, "r", encoding="utf-8") as f:
            aud = json.load(f)
        self.assertEqual(aud["phase1_lazuri_corpus_audit"]["total_entries"], 3256)
        self.assertEqual(aud["phase4_f16r_passage_audit"]["total_tokens_f16r_1_to_4"], 24)
        self.assertTrue(all(not t["exact_norm_match_in_lazuri_corpus"] for t in aud["phase4_f16r_passage_audit"]["token_audit"]))


if __name__ == "__main__":
    unittest.main()
