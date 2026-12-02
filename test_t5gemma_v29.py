import unittest

from span_editor.evaluate_t5gemma_v29 import locations, qwen_outputs, summary
from span_editor.train_t5gemma_v29 import training_example


class V29Tests(unittest.TestCase):
    def test_training_uses_cited_surface_and_gold_span(self):
        edit = {"id": 1, "source_sentences": ["A won in 2020."],
                "edit_index": 0, "span_start": 9, "span_end": 13,
                "new_span": "2021", "old": "A won in 2020.",
                "replacement": "A won in 2021.",
                "reference_ids": [0], "evidence_items": ["A won in 2021."]}
        sample, status = training_example(edit)
        self.assertEqual(status, "usable")
        self.assertEqual(sample[1], "2021")
        self.assertIn("<edit>2020</edit>", sample[0])
        self.assertNotIn("Replacement phrase: 2021", sample[0])
        edit["reference_ids"] = []
        self.assertEqual(training_example(edit)[1], "no_surface_supported_citation")

    def test_location_deduplication_and_qwen_union(self):
        c = {"sentence_index": 0, "start": 1, "end": 2, "evidence_id": 0}
        d = {**c, "start": 3, "end": 4}
        q = {"selected_candidate": c, "predicted": {"full": "a"}}
        v = {"new_trials": [{"candidate": c, "prediction": {"full": "b"}},
                            {"candidate": d, "prediction": None}]}
        self.assertEqual(locations(q, v), [c, d])
        self.assertEqual(qwen_outputs(q, v), ["a", "b"])

    def test_union_never_claims_selected_accuracy(self):
        rows = [{"gold": "g", "qwen_full": "a", "qwen_candidates": ["a"],
                 "t5_trials": [{"full": "g", "status": "valid"}]},
                {"gold": "h", "qwen_full": "h", "qwen_candidates": ["h"],
                 "t5_trials": []}]
        result = summary(rows, 100)
        self.assertEqual(result["combined_union_exact"], 2)
        self.assertEqual(result["t5_extra_beyond_v28"], 1)
        self.assertNotIn("selected_exact", result)


if __name__ == "__main__":
    unittest.main()
