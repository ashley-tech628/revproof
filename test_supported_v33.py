import unittest

from span_editor.evaluate_supported_v33 import summarize
from span_editor.train_supported_v33 import lexical_support


class SupportedV33Tests(unittest.TestCase):
    def test_support_filter_checks_one_citation(self):
        edit = {"old_span": "Maccabi Haifa", "new_span": "Beitar Jerusalem",
                "reference_ids": [0, 1],
                "evidence_items": ["Unrelated page", "Beitar Jerusalem roster"]}
        self.assertTrue(lexical_support(edit))
        edit["evidence_items"][1] = "Jerusalem football roster"
        self.assertFalse(lexical_support(edit))

    def test_no_new_content_is_excluded(self):
        edit = {"old_span": "The Club", "new_span": "the club",
                "reference_ids": [0], "evidence_items": ["The Club"]}
        self.assertFalse(lexical_support(edit))

    def test_v10_row_without_explicit_spans(self):
        edit = {"old": "He plays for Old Club.",
                "replacement": "He plays for New Club.",
                "source_sentences": ["He plays for Old Club."],
                "sentence_index": 0, "reference_ids": [0],
                "evidence_items": ["New Club roster"]}
        self.assertTrue(lexical_support(edit))

    def test_paired_summary(self):
        saved = [
            {"baseline_oracle_exact": False, "baseline_predicted_exact": False,
             "oracle": {"status": "valid", "prediction": {"scores": {"full_exact": True}}},
             "predicted": {"status": "valid", "prediction": {"scores": {"full_exact": True}}},
             "v31_union_exact": False, "v31_plus_v33_top1_union_exact": True},
            {"baseline_oracle_exact": True, "baseline_predicted_exact": True,
             "oracle": {"status": "valid", "prediction": {"scores": {"full_exact": False}}},
             "predicted": {"status": "valid", "prediction": {"scores": {"full_exact": False}}},
             "v31_union_exact": True, "v31_plus_v33_top1_union_exact": True},
        ]
        report = summarize(saved, 100)
        self.assertEqual(report["oracle_paired_gains"], 1)
        self.assertEqual(report["oracle_paired_losses"], 1)
        self.assertEqual(report["v31_plus_v33_top1_union_exact"], 2)


if __name__ == "__main__":
    unittest.main()
