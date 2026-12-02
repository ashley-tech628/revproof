"""V18 hard-negative construction and prompt compatibility."""

import unittest

from span_editor.focused_v17 import target_text
from span_editor.focused_v18 import hard_negative_span, training_cases
from span_editor.locator_v16 import gold_reachable


class FocusedV18Tests(unittest.TestCase):
    def setUp(self):
        self.edit = {
            "id": 17,
            "source_sentences": ["Alice played for Red.", "She lives in York."],
            "evidence_items": ["Current club: Green"],
            "reference_ids": [0],
            "edit_index": 0,
            "old": "Alice played for Red.",
            "replacement": "Alice played for Green.",
            "span_start": 17,
            "span_end": 20,
            "new_span": "Green",
        }

    def test_hard_negative_cannot_render_gold_sentence(self):
        a, b = hard_negative_span("Alice played for Red.",
                                  "Alice played for Green.", 17, 20)
        self.assertLessEqual(b, 17)
        self.assertFalse(gold_reachable("Alice played for Red.",
                                        "Alice played for Green.", a, b))

    def test_one_edit_gets_positive_and_wrong_location(self):
        cases = training_cases(self.edit)
        self.assertEqual(cases[0][1], target_text("Green"))
        self.assertEqual(len(cases), 2)
        self.assertIn(cases[1][2], {"same_sentence_wrong_span",
                                    "wrong_sentence_span"})
        self.assertEqual(cases[1][1], target_text(None))
        self.assertIn("Current club: Green", cases[1][0][1]["content"])

    def test_multi_edit_article_does_not_supply_wrong_location(self):
        self.edit["multi_edit_article"] = True
        self.assertEqual([kind for _, _, kind in training_cases(self.edit)],
                         ["positive"])


if __name__ == "__main__":
    unittest.main()
