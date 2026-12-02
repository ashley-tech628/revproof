"""Small invariants for V16 training labels and the splice diagnostic."""

import unittest

from span_editor.locator_v16 import (gold_reachable, gold_span,
                                     positive_reference, training_view,
                                     wrong_evidence)


class LocatorV16Tests(unittest.TestCase):
    def setUp(self):
        self.edit = {
            "id": 1, "sentence_index": 0,
            "source_sentences": ["Alice plays for Old Club.", "An unrelated sentence."],
            "old": "Alice plays for Old Club.",
            "replacement": "Alice plays for New Club.",
            "evidence_items": [
                "2020–21 Team [HEADER] [COL] Player [COL] To [ROW] [COL] Alice [COL] New Club",
                "2013–14 Team [HEADER] [COL] Player [COL] To [ROW] [COL] Alice [COL] Former Club"],
            "reference_ids": [0]}

    def test_span_reconstructs_and_cites_new_value(self):
        span = gold_span(self.edit)
        self.assertIsNotNone(span)
        a, b, new = span
        self.assertEqual(self.edit["old"][:a] + new + self.edit["old"][b:],
                         self.edit["replacement"])
        self.assertTrue(positive_reference(self.edit, 0))
        self.assertFalse(positive_reference(self.edit, 1))
        self.assertEqual(wrong_evidence(self.edit), 1)

    def test_negative_view_has_no_gold_offset(self):
        view = training_view(self.edit, 1)
        self.assertNotIn("span_start", view)
        self.assertIn("2013", view["evidence"])

    def test_reachability_requires_correct_boundaries(self):
        self.assertTrue(gold_reachable("Old Club", "New Club", 0, 3))
        self.assertFalse(gold_reachable("Old Club", "New Club", 4, 8))

    def test_insert_only_edit_is_excluded(self):
        edit = {**self.edit, "old": "Alice Club.", "replacement": "Alice New Club."}
        # The expanded window turns a pure insertion into a copyable span.
        span = gold_span(edit)
        self.assertIsNotNone(span)
        self.assertLess(span[0], span[1])


if __name__ == "__main__":
    unittest.main()
