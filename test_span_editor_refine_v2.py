"""CPU checks for narrow V2 continuation data and paired prompt reuse."""

import unittest

from span_editor.evaluate_refine_v2 import candidate_prompt
from span_editor.train_refine_v2 import new_example, short_window


class RefineV2Test(unittest.TestCase):
    def test_short_window_reconstructs_without_boundary_spaces(self):
        old = "She plays for the Old Club."
        new = "She plays for the New Club."
        start, end, phrase = short_window(old, new)
        self.assertEqual(old[:start] + phrase + old[end:], new)
        self.assertFalse(old[start:end][0].isspace())
        self.assertFalse(old[start:end][-1].isspace())

    def test_long_rewrite_is_excluded(self):
        old = "A person works for an old team."
        new = "A completely different sentence with many more words."
        self.assertIsNone(short_window(old, new))

    def test_new_prompt_has_cited_evidence_and_no_gold(self):
        row = {"old": "She plays for the Old Club.",
               "replacement": "She plays for the New Club.",
               "source_sentences": ["She plays for the Old Club."],
               "sentence_index": 0, "reference_ids": [1],
               "evidence_items": ["Unrelated Old Club", "Player [COL] New Club"]}
        question, target = new_example(row, 80)
        self.assertIn("Evidence: (1) Player [COL] New Club", question)
        self.assertIn("Removed text: Old", question)
        self.assertEqual(target, "New")
        self.assertNotIn("She plays for the New Club.", question)

    def test_inference_prompt_reuses_saved_v2_evidence_order(self):
        source = {"source_sentences": ["She plays for Old Club."],
                  "evidence_items": ["Club [COL] New Club", "Other club"]}
        item = {"sentence_index": 0, "evidence_id": 0,
                "infiller_evidence_ids": [0, 1], "start": 14, "end": 17}
        question, evidence = candidate_prompt(source, item)
        self.assertIn("(0) Club [COL] New Club (1) Other club", evidence)
        self.assertIn("Missing text:", question)


if __name__ == "__main__":
    unittest.main()
