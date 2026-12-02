import unittest

from span_editor.multiloc_v28 import select_diverse


class MultilocTest(unittest.TestCase):
    def test_prioritizes_new_sentence_then_new_span(self):
        baseline = {"sentence_index": 0, "start": 2, "end": 4}
        pool = [baseline, {"sentence_index": 0, "start": 3, "end": 5},
                {"sentence_index": 1, "start": 1, "end": 2},
                {"sentence_index": 2, "start": 4, "end": 6}]
        out = select_diverse(pool, baseline, 3)
        self.assertEqual([x["sentence_index"] for x in out], [1, 0, 2])

    def test_deduplicates_same_location_across_evidence(self):
        baseline = None
        pool = [{"sentence_index": 0, "start": 2, "end": 4, "evidence_id": 0},
                {"sentence_index": 0, "start": 2, "end": 4, "evidence_id": 1}]
        self.assertEqual(len(select_diverse(pool, baseline, 3)), 1)
        self.assertEqual(select_diverse(pool, baseline, 0), [])


if __name__ == "__main__":
    unittest.main()
