import unittest

from span_editor.focused_sentence_v36 import prompt_messages, parse_sentence
from span_editor.train_sentence_v36 import eligible
from span_editor.evaluate_sentence_v36 import sentence_prediction, condition_summary


class SentenceV36Test(unittest.TestCase):
    def setUp(self):
        self.row = {"id": 1, "source_dataset": "FRUIT-WIKI-span-v2",
                    "source_sentences": ["Ada joined Old FC on loan from Blue FC."],
                    "evidence_items": ["Ada [HEADER] --- [COL] Player [COL] Joined "
                                       "[ROW] --- [COL] Ada [COL] New FC"],
                    "reference_ids": [0], "edit_index": 0,
                    "old": "Ada joined Old FC on loan from Blue FC.",
                    "replacement": "Ada joined New FC.",
                    "span_start": 11, "span_end": 38, "new_span": "New FC",
                    "source": "Ada joined Old FC on loan from Blue FC.",
                    "gold": "Ada joined New FC."}

    def test_prompt_keeps_raw_evidence_and_adds_aligned_fields(self):
        loc = {"sentence_index": 0, "start": 11, "end": 38, "evidence_id": 0}
        message = prompt_messages(self.row, loc)[-1]["content"]
        self.assertIn("verbatim: " + self.row["evidence_items"][0], message)
        self.assertIn("Joined: New FC", message)
        self.assertNotIn("Ada joined New FC.", message)

    def test_unreliable_table_preserved_without_fake_fields(self):
        source = {**self.row, "evidence_items": ["X [HEADER] A [COL] B [ROW] C"]}
        loc = {"sentence_index": 0, "start": 11, "end": 38, "evidence_id": 0}
        message = prompt_messages(source, loc)[-1]["content"]
        self.assertIn(source["evidence_items"][0], message)
        self.assertNotIn("Aligned table row", message)

    def test_full_sentence_removes_old_loan_clause(self):
        loc = {"sentence_index": 0, "start": 11, "end": 38, "evidence_id": 0}
        prediction = sentence_prediction(self.row, loc, "Ada joined New FC.")
        self.assertEqual(prediction["full"], self.row["gold"])
        self.assertTrue(prediction["scores"]["full_exact"])
        self.assertNotIn("loan", prediction["full"])
        self.assertEqual(parse_sentence("Ada joined New FC.", self.row["old"])[1], "valid")
        self.assertEqual(parse_sentence(self.row["old"], self.row["old"])[1], "unchanged")

    def test_wrong_sentence_does_not_gain_exact(self):
        row = {**self.row, "source_sentences": ["Context.", self.row["old"]],
               "source": "Context. " + self.row["old"],
               "gold": "Context. " + self.row["replacement"], "edit_index": 1}
        loc = {"sentence_index": 0, "start": 0, "end": 7, "evidence_id": 0}
        prediction = sentence_prediction(row, loc, "Changed.")
        self.assertFalse(prediction["scores"]["full_exact"])
        self.assertFalse(prediction["scores"]["replacement_exact"])

    def test_selection_requires_surface_support_and_reconstructable_span(self):
        detail, reason = eligible(self.row)
        self.assertIsNotNone(detail, reason)
        self.assertEqual(detail["kind"], "table")
        bad = {**self.row, "evidence_items": ["Unrelated information."]}
        self.assertIsNone(eligible(bad)[0])

    def test_paired_accounting(self):
        old = sentence_prediction(self.row, None, None)
        new = sentence_prediction(self.row,
            {"sentence_index": 0, "start": 11, "end": 38, "evidence_id": 0},
            self.row["replacement"])
        saved = [{"predicted": {"baseline_prediction": old,
                                "raw_prediction": new,
                                "chosen_prediction": new, "status": "valid"}}]
        result = condition_summary(saved, "predicted")
        self.assertEqual(result["paired_gains"], 1)
        self.assertEqual(result["paired_losses"], 0)


if __name__ == "__main__":
    unittest.main()
