import unittest

from span_editor.evaluate_v34_recheck import recheck_messages, summarize


class RecheckTests(unittest.TestCase):
    def test_prompt_uses_only_deployment_fields_and_first_pass(self):
        source = {"source_sentences": ["Old Club won."],
                  "evidence_items": ["New Club won."],
                  "gold": "SECRET GOLD", "new_span": "SECRET SPAN"}
        loc = {"sentence_index": 0, "start": 0, "end": 8, "evidence_id": 0}
        messages = recheck_messages(source, loc, "Old Club")
        text = " ".join(item["content"] for item in messages)
        self.assertIn("New Club won.", text)
        self.assertIn("First-pass replacement", text)
        self.assertNotIn("SECRET", text)

    def test_summary_separates_selected_and_oracle_union(self):
        rows = [{"baseline_exact": True, "recheck_exact": False,
                 "baseline_full": "a", "recheck_full": "b",
                 "baseline_edit_f1": 1.0, "recheck_edit_f1": 0.5,
                 "status": "valid"},
                {"baseline_exact": False, "recheck_exact": True,
                 "baseline_full": "a", "recheck_full": "b",
                 "baseline_edit_f1": 0.0, "recheck_edit_f1": 1.0,
                 "status": "valid"}]
        result = summarize(rows, 100)
        self.assertEqual(result["frozen_rows_1_based"], [101, 102])
        self.assertEqual(result["paired_gains"], 1)
        self.assertEqual(result["paired_losses"], 1)
        self.assertEqual(result["union_exact"], 2)


if __name__ == "__main__":
    unittest.main()
