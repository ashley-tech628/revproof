import unittest

from span_editor.probe_locator_v30 import expand_spans, lexical_pairs, summarize


class V30ProbeTests(unittest.TestCase):
    def test_lexical_pair_uses_only_source_and_evidence(self):
        source = {"source_sentences": ["Shelbourne play in the Premier Division.",
                                       "An unrelated note."],
                  "evidence_items": ["Shelbourne_FC [ROW] First Division",
                                     "Unrelated_FC other facts"]}
        pairs = lexical_pairs(source, [], 2)
        self.assertEqual(pairs[0], {"sentence_index": 0, "evidence_id": 0})

    def test_word_expansion_keeps_bounded_unique_windows(self):
        source = {"source_sentences": ["The film was made in 1949 in Italy."]}
        base = [{"sentence_index": 0, "start": 21, "end": 25,
                 "evidence_id": 0}]
        variants = expand_spans(source, base)
        self.assertTrue(variants)
        self.assertTrue(all(c["end"] - c["start"] <= 80 for c in variants))
        self.assertEqual(len({(c["start"], c["end"]) for c in variants}), len(variants))

    def test_summary_recovery_is_separate_from_accuracy(self):
        row = {"id": 1, "baseline": {"joint_reachable": False},
               "pool_before_expansion": {"joint_reachable": True},
               "pool_after_expansion": {"joint_reachable": True},
               "budget_reachable": {str(n): True for n in (8, 16, 32, 64, 128)}}
        result = summarize([row], 100)
        self.assertEqual(result["recovered_ids"], [1])
        self.assertNotIn("exact", result)


if __name__ == "__main__":
    unittest.main()
