import unittest

from span_editor.candidate_v21 import training_cases


class CandidateTrainingTest(unittest.TestCase):
    def test_reconstructable_locator_window_is_supervised(self):
        old = "Ada works for Old Club."
        start = old.index("Old")
        row = {
            "id": 1, "edit_index": 0, "old": old,
            "replacement": "Ada works for New Club.",
            "source_sentences": [old], "evidence_items": ["Ada New Club", "Another Club"],
            "reference_ids": [0], "span_start": start, "span_end": start + 3,
            "new_span": "New",
        }
        proposals = [
            {"sentence_index": 0, "start": start, "end": start + 3, "evidence_id": 0},
            {"sentence_index": 0, "start": start, "end": start + 8, "evidence_id": 0},
            {"sentence_index": 0, "start": start, "end": start + 8, "evidence_id": 1},
            {"sentence_index": 0, "start": 0, "end": 3, "evidence_id": 0},
        ]
        cases = training_cases(row, proposals)
        self.assertEqual([kind for _, _, kind in cases],
                         ["gold_positive", "proposal_positive"])
        self.assertIn('"replacement":"New Club"', cases[1][1])


if __name__ == "__main__":
    unittest.main()
