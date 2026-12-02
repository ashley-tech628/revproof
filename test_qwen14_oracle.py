import unittest

from span_editor.probe_qwen14_oracle import gold_context_view, oracle_messages


class Qwen14OracleTest(unittest.TestCase):
    def test_gold_location_and_reference_without_gold_text_leak(self):
        row = {"source_sentences": ["A played for Old Team."],
               "evidence_items": ["Club | Player\nNew Team | A", "UNSELECTED"],
               "edit_index": 0, "span_start": 13, "span_end": 21,
               "reference_ids": [0], "gold": "SECRET TARGET",
               "new_span": "SECRET TARGET"}
        view = gold_context_view(row)
        self.assertEqual(view["old_span"], "Old Team")
        self.assertEqual(view["evidence_ids"], [0])
        prompt = str(oracle_messages(row, view))
        self.assertIn("New Team | A", prompt)
        self.assertIn("Old text to replace: Old Team", prompt)
        self.assertNotIn("SECRET TARGET", prompt)
        self.assertNotIn("UNSELECTED", prompt)

    def test_no_cited_reference_does_not_invent_oracle_evidence(self):
        self.assertIsNone(gold_context_view({"reference_ids": []}))


if __name__ == "__main__":
    unittest.main()
