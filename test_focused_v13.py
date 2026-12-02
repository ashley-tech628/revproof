import json
import unittest

from span_editor.evaluate_focused_v13 import select_prediction
from span_editor.focused_v13 import (answer, focused_messages,
                                     safe_negative, training_cases, view_for)
from span_editor.train_focused_v13 import matching_pairs


def sample():
    return {"id": 1, "source_dataset": "FRUIT-WIKI-span-v2", "split": "train",
            "source_sentences": ["A plays for Old Club team."],
            "source": "A plays for Old Club team.",
            "old": "A plays for Old Club team.",
            "replacement": "A plays for New Club team.",
            "gold": "A plays for New Club team.",
            "edit_index": 0, "span_start": 12, "span_end": 20,
            "new_span": "New Club", "reference_ids": [0],
            "evidence_items": ["Team [HEADER] [COL] Player [COL] Club "
                               "[ROW] [COL] A [COL] New Club",
                               "Old Club history"]}


class FocusedV13Test(unittest.TestCase):
    def test_training_cases_include_positive_and_safe_negative(self):
        row = sample()
        cases = training_cases(row, "v2", [{"sentence_index": 0, "evidence_id": 1}])
        self.assertEqual([case[2] for case in cases],
                         ["positive_with_oof_distractor", "negative_oof"])
        self.assertEqual(cases[0][1], "New Club")
        self.assertIsNone(cases[1][1])
        self.assertEqual(cases[0][0]["evidence_ids"], [0, 1])
        self.assertEqual(cases[1][0]["evidence_ids"], [1])
        self.assertEqual(json.loads(answer("New Club"))["candidate"], 0)
        self.assertEqual(json.loads(answer(None))["candidate"], None)

    def test_prompt_does_not_include_target_or_v2_suggestion(self):
        row = sample()
        row["gold"] = "SECRET GOLD"
        view = view_for(row, 0, 12, 20, [0])
        prompt = str(focused_messages(row, view))
        self.assertIn("Old text to replace: Old Club", prompt)
        self.assertIn("Club = New Club", prompt)
        self.assertNotIn("SECRET GOLD", prompt)
        self.assertNotIn("V2 suggestion", prompt)

    def test_wrong_evidence_with_target_name_is_not_negative(self):
        self.assertFalse(safe_negative("Old Club", "New Club", "A at New Club"))

    def test_expanded_v10_edit_reconstructs_full_target(self):
        row = sample()
        row["sentence_index"] = 0
        cases = training_cases(row, "v10", max_span_chars=160)
        self.assertGreaterEqual(len(cases), 2)
        for view, phrase, label in cases:
            if phrase is not None:
                self.assertEqual(view["left"] + phrase + view["right"],
                                 row["replacement"])

    def test_mismatched_oof_data_is_ignored(self):
        row = sample()
        v4 = {1: {"source_sentences": row["source_sentences"],
                  "evidence_items": row["evidence_items"]}}
        oof = {1: [{"sentence_index": 0, "evidence_id": 1}]}
        self.assertEqual(len(matching_pairs(row, v4, oof)), 1)
        v4[1]["evidence_items"] = ["different"]
        self.assertEqual(matching_pairs(row, v4, oof), ())

    def test_prediction_rejects_splice_repeat_and_selects_next(self):
        row = sample()
        views = [view_for(row, 0, 12, 20, [0]),
                 view_for(row, 0, 12, 20, [0])]
        attempts = [{"answer": answer("New Club team")},
                    {"answer": answer("New Club")}]
        prediction, index = select_prediction(row, views, attempts, 160)
        self.assertEqual(index, 1)
        self.assertTrue(prediction["scores"]["full_exact"])


if __name__ == "__main__":
    unittest.main()
