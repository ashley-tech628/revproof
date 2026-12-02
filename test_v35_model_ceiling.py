import unittest
from unittest.mock import patch

from span_editor.evaluate_model_ceiling_v35 import condition_summary, one_condition


class ModelCeilingTests(unittest.TestCase):
    def test_invalid_output_falls_back_to_baseline(self):
        row = {"id": 1, "source": "Old Club won.", "gold": "New Club won.",
               "source_sentences": ["Old Club won."], "old": "Old Club won.",
               "replacement": "New Club won.", "edit_index": 0}
        baseline = {"replacement": "New Club won.", "full": "New Club won.",
                    "scores": {"full_exact": True, "edit_content_f1": 1.0}}
        source = {"source_sentences": row["source_sentences"],
                  "evidence_items": ["New Club won."]}
        location = {"sentence_index": 0, "start": 0, "end": 8, "evidence_id": 0}
        with patch("span_editor.evaluate_model_ceiling_v35.generate",
                   return_value=({"phrase": None}, "invalid_json")):
            result = one_condition(row, baseline, source, location,
                                   None, None, 512, 64, None)
        self.assertIs(result["fallback_prediction"], baseline)
        self.assertFalse(result["raw_prediction"]["scores"]["full_exact"])

    def test_summary_counts_unique_gain_and_loss(self):
        def score(hit):
            return {"scores": {"full_exact": hit, "edit_content_f1": float(hit)}}
        rows = []
        for old, new in ((True, False), (False, True), (True, True)):
            rows.append({"baseline_predicted": score(old),
                         "predicted": {"raw_prediction": score(new),
                                       "fallback_prediction": score(new),
                                       "status": "valid"}})
        result = condition_summary(rows, "predicted")
        self.assertEqual(result["paired_gains"], 1)
        self.assertEqual(result["paired_losses"], 1)
        self.assertEqual(result["posthoc_union_exact"], 3)


if __name__ == "__main__":
    unittest.main()
