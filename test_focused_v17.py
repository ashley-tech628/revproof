"""V17 format, source isolation, and paired candidate regression tests."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch
from tempfile import TemporaryDirectory
import json
from pathlib import Path

from span_editor.evaluate_focused_v17 import (
    candidate_pool, load_resume_prefix, run_one, select_confident_trial)
from span_editor.focused_v17 import parse_answer, prompt_messages, target_text


class V17Tests(unittest.TestCase):
    def setUp(self):
        self.source = {"source_sentences": ["A played for Red.", "He joined Blue."],
                       "evidence_items": ["Club: Green\nDate: 2021"]}

    def test_prompt_marks_span_and_excludes_labels(self):
        messages = prompt_messages(self.source, 0, 13, 16, 0)
        self.assertIn("<edit>Red</edit>", messages[1]["content"])
        self.assertIn("Green", messages[1]["content"])
        self.assertNotIn("gold", messages[1]["content"])

    def test_answer_parser(self):
        self.assertEqual(parse_answer(target_text("Green"), "Red"), ("Green", "valid"))
        self.assertEqual(parse_answer(target_text(None), "Red"), (None, "keep"))
        self.assertEqual(parse_answer(target_text("Red"), "Red"), (None, "unchanged"))
        self.assertEqual(parse_answer('{"replacement":"Green","reason":"x"}', "Red"),
                         (None, "invalid_schema"))

    def test_candidate_interleaving(self):
        a = {"sentence_index": 0, "start": 2, "end": 5, "evidence_id": 0}
        b = {"sentence_index": 0, "start": 7, "end": 9, "evidence_id": 0}
        c = {"sentence_index": 1, "start": 3, "end": 8, "evidence_id": 0}
        pool = candidate_pool({"candidates": [a, b]},
                              {"predicted_candidates": [a, c]}, 3)
        self.assertEqual([p["origin"] for p in pool], ["v2", "v2", "v16"])
        self.assertEqual([(p["start"], p["end"]) for p in pool], [(2, 5), (7, 9), (3, 8)])
        alternate = candidate_pool({"candidates": [a, b]},
                                   {"predicted_candidates": [a, c]}, 3,
                                   first="v16")
        self.assertEqual([p["origin"] for p in alternate], ["v16", "v16", "v2"])

    def test_empty_reference_keeps_oracle_but_runs_predicted(self):
        row = {**self.source, "id": 1, "source": "A played for Red. He joined Blue.",
               "gold": "A played for Green. He joined Blue.",
               "old": "A played for Red.", "replacement": "A played for Green.",
               "edit_index": 0, "span_start": 13, "span_end": 16,
               "reference_ids": [], "evidence": "Club: Green"}
        candidate = {"sentence_index": 0, "start": 13, "end": 16,
                     "evidence_id": 0}
        args = SimpleNamespace(oracle_only=False, max_candidates=4,
                               candidate_order="v2", max_input_tokens=512,
                               max_target_tokens=64)
        with patch("span_editor.evaluate_focused_v17.generate",
                   return_value=({"raw": target_text("Green"), "phrase": "Green"}, "valid")):
            result = run_one(None, None, row, {"candidates": [candidate],
                         "v2_forced": {"full": row["source"]}},
                         {"predicted_candidates": []}, args, None)
        self.assertEqual(result["oracle_status"], "no_cited_reference")
        self.assertIsNone(result["oracle_input"])
        self.assertTrue(result["predicted"]["scores"]["full_exact"])

    def test_resume_prefix_validates_order(self):
        a = {"sentence_index": 0, "start": 2, "end": 5, "evidence_id": 0}
        v2 = [{"id": 1, "v2_forced": {"full": "source"}, "candidates": [a]}]
        b = {"sentence_index": 0, "start": 7, "end": 9, "evidence_id": 0}
        v16 = [{"id": 1, "predicted_candidates": [b]}]
        saved = {"id": 1, "v2_forced": {"full": "source"},
                 "trials": [{"origin": "v2", **a}]}
        with TemporaryDirectory() as temp:
            path = Path(temp) / "predictions.jsonl"
            path.write_text(json.dumps(saved) + "\n", encoding="utf-8")
            self.assertEqual(len(load_resume_prefix(path, v2, v16, "v2", 4)), 1)
            with self.assertRaises(ValueError):
                load_resume_prefix(path, v2, v16, "v16", 4)

    def test_confidence_selection_ignores_invalid_and_breaks_ties_by_rank(self):
        trials = [
            {"status": "invalid_json", "answer": {"phrase": None,
             "mean_token_logprob": 0.0}},
            {"status": "valid", "answer": {"phrase": "Green",
             "mean_token_logprob": -0.2}},
            {"status": "valid", "answer": {"phrase": "Blue",
             "mean_token_logprob": -0.2}},
        ]
        self.assertIs(select_confident_trial(trials), trials[1])

    def test_evaluate_all_keeps_first_valid_and_scores_every_candidate(self):
        row = {**self.source, "id": 1,
               "source": "A played for Red. He joined Blue.",
               "gold": "A played for Red. He joined Green.",
               "old": "He joined Blue.", "replacement": "He joined Green.",
               "edit_index": 1, "span_start": 10, "span_end": 14,
               "reference_ids": [0], "evidence": "Club: Green"}
        wrong = {"sentence_index": 0, "start": 13, "end": 16, "evidence_id": 0}
        right = {"sentence_index": 1, "start": 10, "end": 14, "evidence_id": 0}
        args = SimpleNamespace(oracle_only=False, evaluate_all=True,
                               max_candidates=4, candidate_order="v2",
                               max_input_tokens=512, max_target_tokens=64)
        outputs = [({"phrase": "Green", "mean_token_logprob": -0.1}, "valid"),
                   ({"phrase": "Yellow", "mean_token_logprob": -0.8}, "valid"),
                   ({"phrase": "Green", "mean_token_logprob": -0.2}, "valid")]
        with patch("span_editor.evaluate_focused_v17.positive_reference",
                   return_value=True), patch(
                       "span_editor.evaluate_focused_v17.generate",
                       side_effect=outputs):
            result = run_one(None, None, row,
                             {"candidates": [wrong, right],
                              "v2_forced": {"full": row["source"]}},
                             {"predicted_candidates": []}, args, None)
        self.assertEqual(len(result["trials"]), 2)
        self.assertFalse(result["predicted"]["scores"]["full_exact"])
        self.assertTrue(result["confidence_selected"]["scores"]["full_exact"])
        self.assertEqual([t["retrospective_full_exact"] for t in result["trials"]],
                         [False, True])


if __name__ == "__main__":
    unittest.main()
