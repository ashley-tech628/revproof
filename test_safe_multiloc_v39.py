import unittest
from unittest.mock import patch

from span_editor.safe_select_v39 import range_gate, safe_choose
from span_editor.evaluate_safe_multiloc_v39 import run_one


def qwen(old, location, score=-0.3):
    return {"predicted": {"full": old, "replacement": old},
            "selected_candidate": location,
            "trials": [{**location, "status": "valid",
                        "answer": {"mean_token_logprob": score}}]}


def trial(location, phrase, full, score=-0.05):
    return {"location": location, "status": "valid",
            "answer": {"phrase": phrase, "mean_token_logprob": score},
            "prediction": {"full": full, "replacement": full}}


class SafeSelectionTests(unittest.TestCase):
    def test_shorter_span_cannot_retain_old_league(self):
        old = "Alice plays for OldCo in the Old League."
        begin = old.index("OldCo")
        base = {"sentence_index": 0, "start": begin,
                "end": old.index("League") + len("League"), "evidence_id": 0}
        short = {**base, "end": begin + len("OldCo")}
        source = {"source_sentences": [old], "evidence_items": ["NewCo"]}
        accepted, reason = range_gate(source, base, trial(short, "NewCo", "candidate"))
        self.assertFalse(accepted)
        self.assertEqual(reason, "old_relation_left_outside_edit")

    def test_expanded_span_can_replace_old_relation(self):
        old = "Alice plays for OldCo on loan from ParentCo."
        begin = old.index("OldCo")
        base = {"sentence_index": 0, "start": begin,
                "end": begin + len("OldCo"), "evidence_id": 0}
        expanded = {**base, "end": old.index("ParentCo") + len("ParentCo")}
        source = {"source_sentences": [old], "evidence_items": ["NewCo"]}
        self.assertTrue(range_gate(source, base, trial(expanded, "NewCo", "candidate"))[0])

    def test_different_sentence_needs_literal_table_pair(self):
        table = ("Star_list [HEADER] [COL] Constellation [COL] Designation "
                 "[ROW] [COL] Centaurus [COL] WASP-15")
        source = {"source_sentences": ["WASP-15 lies in Hydra.",
                                       "It has a known planet."],
                  "evidence_items": [table, "WASP-15 lies in Centaurus."]}
        base = {"sentence_index": 1, "start": 3, "end": 8, "evidence_id": 0}
        new = {"sentence_index": 0, "start": 16, "end": 21, "evidence_id": 0}
        self.assertEqual(range_gate(source, base, trial(new, "Centaurus", "candidate")),
                         (True, "direct_table_pair"))
        new["evidence_id"] = 1
        self.assertEqual(range_gate(source, base, trial(new, "Centaurus", "candidate"))[0],
                         False)

    def test_score_winner_falls_back_when_clause_is_retained(self):
        old = "Alice plays for OldCo on loan from ParentCo."
        start = old.index("OldCo")
        baseline = {"sentence_index": 0, "start": start,
                    "end": old.index("ParentCo") + len("ParentCo"), "evidence_id": 0}
        short = {**baseline, "end": start + len("OldCo")}
        source = {"source_sentences": [old], "evidence_items": ["NewCo"]}
        best = trial(short, "NewCo", "Alice plays for NewCo on loan from ParentCo.")
        selected, decision = safe_choose(source, qwen("Alice plays for NewCo.", baseline), [best])
        self.assertEqual(selected, "Alice plays for NewCo.")
        self.assertEqual(decision["v39_reason"], "kept_baseline")
        self.assertEqual(decision["safe_alternatives"], 0)

    def test_selects_second_best_when_best_keeps_stale_relation(self):
        old = "Alice plays for OldCo in the Old League."
        begin = old.index("OldCo")
        baseline = {"sentence_index": 0, "start": begin,
                    "end": old.index("League") + len("League"), "evidence_id": 0}
        short = {**baseline, "end": begin + len("OldCo")}
        wide = {**baseline, "end": old.index("League") + len("League")}
        source = {"source_sentences": [old], "evidence_items": ["NewCo"]}
        proposals = [trial(short, "NewCo", "Alice plays for NewCo in the Old League.", -0.01),
                     trial(wide, "NewCo", "Alice plays for NewCo.", -0.02)]
        selected, decision = safe_choose(source, qwen(old, baseline), proposals)
        self.assertEqual(selected, "Alice plays for NewCo.")
        self.assertEqual(decision["selected_trial_index"], 1)

    def test_restored_loan_requires_explicit_loan_evidence(self):
        old = "Alice plays for OldCo on loan from ParentCo."
        location = {"sentence_index": 0, "start": old.index("OldCo"),
                    "end": old.index("ParentCo") + len("ParentCo"), "evidence_id": 0}
        source = {"source_sentences": [old],
                  "evidence_items": ["Alice joined NewCo; fee undisclosed."]}
        new = trial(location, "NewCo on loan from ParentCo",
                    "Alice plays for NewCo on loan from ParentCo.")
        accepted, reason = range_gate(source, location, new,
                                      "Alice plays for NewCo.")
        self.assertEqual((accepted, reason), (False, "unsupported_old_loan_restored"))

    def test_generator_sees_only_source_and_evidence(self):
        old = "WASP-15 lies in Hydra."
        location = {"sentence_index": 0, "start": old.index("Hydra"),
                    "end": old.index("Hydra") + len("Hydra"), "evidence_id": 0}
        table = ("Star_list [HEADER] [COL] Constellation [COL] Designation "
                 "[ROW] [COL] Centaurus [COL] WASP-15")
        row = {"id": 1, "source": old, "source_sentences": [old],
               "evidence": table, "evidence_items": [table],
               "gold": "WASP-15 lies in Centaurus.",
               "replacement": "WASP-15 lies in Centaurus."}
        base = {"predicted": {"full": old, "replacement": old},
                "selected_candidate": None}
        def fake_generate(_model, _tok, source, _loc, *_rest):
            self.assertNotIn("gold", source)
            return {"phrase": "Centaurus", "mean_token_logprob": -0.05}, "valid"
        with patch("span_editor.evaluate_safe_multiloc_v39.proposal_pool", return_value=[location]), \
             patch("span_editor.evaluate_safe_multiloc_v39.generate", side_effect=fake_generate):
            result = run_one(row, base, {}, {}, {}, None, None,
                             {"max_input_tokens": 512, "max_target_tokens": 64}, None)
        self.assertEqual(result["selected_full"], row["gold"])
        self.assertEqual(result["decision"]["v39_reason"], "direct_table_pair")


if __name__ == "__main__":
    unittest.main()
