"""Check that boundary augmentation preserves every training target."""

import json
import unittest

from span_editor.focused_v19 import (equivalent_windows,
                                     replacement_for_window, training_cases)


class FocusedV19Tests(unittest.TestCase):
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

    def test_equivalent_windows_are_exact_and_bounded(self):
        old, new = self.edit["old"], self.edit["replacement"]
        spans = equivalent_windows(old, new, (17, 20, "Green"),
                                   max_variants=4, key=17)
        self.assertGreaterEqual(len(spans), 2)
        self.assertEqual(spans[0], (17, 20, "Green"))
        for a, b, phrase in spans:
            self.assertEqual(old[:a] + phrase + old[b:], new)
            self.assertLessEqual(b - a, 80)
            self.assertLessEqual(len(phrase), 80)

    def test_no_replacement_at_wrong_location(self):
        self.assertIsNone(replacement_for_window("Alice played for Red.",
                          "Alice played for Green.", 0, 5))

    def test_suffix_and_unicode(self):
        old = "Trøndelag was old"
        start = old.index("old")
        self.assertEqual(replacement_for_window(old,
                         "Trøndelag was new", start, start + 3), "new")

    def test_training_uses_same_prompt_and_only_positive_labels(self):
        cases = training_cases(self.edit, max_variants=4)
        self.assertGreaterEqual(len(cases), 2)
        self.assertTrue(all(kind.endswith("positive") for _, _, kind in cases))
        self.assertTrue(all("New evidence: Current club: Green" in
                            messages[1]["content"] for messages, _, _ in cases))
        self.assertTrue(all(json.loads(answer)["replacement"] is not None
                            for _, answer, _ in cases))


if __name__ == "__main__":
    unittest.main()
