"""Tests for deterministic edit-window alignment and source preservation."""

import unittest

from span_editor.evaluate import make_prediction
from span_editor.evaluate_window_v11 import choose, relaxed_silver, window_coverage
from span_editor.recheck_window_v11 import recheck
from span_editor.window_v11 import (choose_evidence, expand_window,
                                    inference_prompt, minimal_window,
                                    restore_boundary_whitespace, training_windows)


class EditWindowV11Test(unittest.TestCase):
    def test_minimal_and_expanded_roundtrip(self):
        old = "The fox sparrow is a large American sparrow."
        new = "The fox sparrow is a large New World sparrow."
        windows = training_windows(old, new, 40)
        self.assertEqual(len(windows), 2)
        for start, end, phrase in windows:
            self.assertEqual(old[:start] + phrase + old[end:], new)
        self.assertGreater(windows[1][1] - windows[1][0],
                           windows[0][1] - windows[0][0])

    def test_insertion_also_has_nonempty_source_window(self):
        old = "She joined the club."
        new = "She joined the new club."
        start, end, phrase = minimal_window(old, new)
        self.assertLess(start, end)
        self.assertEqual(old[:start] + phrase + old[end:], new)

    def test_generated_window_keeps_source_boundary_spaces(self):
        self.assertEqual(restore_boundary_whitespace(" is a ", "is a"), " is a ")
        self.assertEqual(restore_boundary_whitespace("is a ", "is a"), "is a ")
        self.assertEqual(restore_boundary_whitespace("is a", "is a"), "is a")

    def test_numeric_reference_choice_and_inference_prompt(self):
        row = {"old": "The score was 3.", "replacement": "The score was 5.",
               "reference_ids": [0, 1], "evidence_items": [
                   "Unrelated table: 6.", "Score [HEADER] [COL] Goals [ROW] [COL] 5"],
               "source_sentences": ["The score was 3."], "sentence_index": 0}
        self.assertEqual(choose_evidence(row), 1)
        self.assertIsNone(choose_evidence({**row, "reference_ids": [0]}))
        view = {"source_sentences": row["source_sentences"],
                "evidence_items": row["evidence_items"]}
        text = inference_prompt(view, 0, 1, 14, 15)
        self.assertIn("Evidence: (1) Score", text)
        self.assertNotIn("The score was 5.", text)

    def test_uncited_new_content_is_not_treated_as_training_evidence(self):
        row = {"old": "She played for Westfield.",
               "replacement": "She played for Eastfield.",
               "reference_ids": [0],
               "evidence_items": ["Unrelated table about another team."]}
        self.assertIsNone(choose_evidence(row))

    def test_window_coverage_is_diagnostic_only(self):
        row = {"old": "The fox sparrow is a large American sparrow.",
               "edit_index": 0, "reference_ids": [2],
               "span_start": 27, "span_end": 35}
        candidates = [{"sentence_index": 0, "evidence_id": 2,
                       "start": 16, "end": 21}]
        self.assertFalse(window_coverage(row, candidates, 0))
        self.assertTrue(window_coverage(row, candidates, 40))
        candidates[0]["evidence_id"] = 1
        self.assertFalse(window_coverage(row, candidates, 40))

    def test_candidate_selection_never_uses_gold(self):
        candidates = [
            {"checks": ["unchanged_phrase"], "rank_score": 2,
             "pair_rank": 0, "span_rank": 0, "selector_probability": .9,
             "score_above_null": 1},
            {"checks": [], "rank_score": 1, "pair_rank": 1, "span_rank": 0,
             "selector_probability": .7, "score_above_null": 1},
        ]
        self.assertIs(choose(candidates), candidates[1])

    def test_relaxed_exact_ignores_punctuation_but_requires_change(self):
        row = {"edit_index": 0, "gold": "She joined Eastern Club."}
        prediction = {"sentence_index": 0, "full": "She joined eastern club!",
                      "scores": {"changed": True, "replacement_lcs_f1": 1.0,
                                 "edit_content_f1": 1.0}}
        self.assertTrue(relaxed_silver(row, prediction)["normalized_exact"])
        prediction["scores"]["changed"] = False
        self.assertFalse(relaxed_silver(row, prediction)["normalized_exact"])

    def test_saved_output_recheck_restores_exact_revision(self):
        row = {"source": "He is a coach.", "gold": "He was a coach.",
               "old": "He is a coach.", "replacement": "He was a coach.",
               "source_sentences": ["He is a coach."], "edit_index": 0,
               "evidence_items": ["He was a coach."]}
        prior = {"candidates": [{"sentence_index": 0, "evidence_id": 0,
                                 "start": 2, "end": 8, "answer": "was a",
                                 "phrase": "was a", "checks": [],
                                 "pair_rank": 0, "span_rank": 0,
                                 "rank_score": 1, "selector_probability": .9,
                                 "score_above_null": 1}],
                 "v2_forced": make_prediction(row, None, None, None, "", 240)}
        repaired, affected = recheck(row, prior, 240, .5, 0)
        self.assertEqual(affected, 1)
        self.assertTrue(repaired["v11_forced"]["scores"]["full_exact"])


if __name__ == "__main__":
    unittest.main()
