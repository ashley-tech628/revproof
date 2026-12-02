import unittest

from span_editor.probe_candidates_v24 import inspect, summarize


class CandidateCoverageTest(unittest.TestCase):
    def setUp(self):
        self.edit = {"id": 7, "sentence_index": 0,
                     "source_sentences": ["Ada works for Old Club.", "Unrelated sentence."],
                     "old": "Ada works for Old Club.",
                     "replacement": "Ada works for New Club.",
                     "evidence_items": ["Ada moved to New Club", "Ada at Old Club"],
                     "reference_ids": [0]}
        self.right = {"sentence_index": 0, "start": 14, "end": 22,
                      "evidence_id": 0}

    def test_coverage_reasons_partition_missed_candidates(self):
        wrong_sentence = {**self.right, "sentence_index": 1,
                          "start": 0, "end": 9}
        wrong_evidence = {**self.right, "evidence_id": 1}
        wrong_span = {**self.right, "start": 0, "end": 3}
        pools = [
            ([wrong_sentence], "missing_target_sentence"),
            ([wrong_evidence], "missing_cited_pair"),
            ([wrong_span], "missing_reconstructable_span"),
            ([wrong_evidence, wrong_span],
             "cited_pair_span_on_different_candidates"),
            ([self.right], "reachable"),
        ]
        inspected = []
        for pool, expected in pools:
            row = inspect(self.edit, pool)
            self.assertEqual(row["reason"], expected)
            inspected.append(row)
        counts = summarize(inspected)
        self.assertEqual(counts["n"], 5)
        self.assertEqual(sum(counts["mutually_exclusive_reasons"].values()), 5)
        self.assertEqual(counts["components"]["joint_reachable"], 1)


if __name__ == "__main__":
    unittest.main()
