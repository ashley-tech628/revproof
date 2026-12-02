import unittest
from unittest.mock import patch

from span_editor.evaluate_multiloc_v38 import run_one, summarize
from span_editor.select_multiloc_v38 import baseline_score, choose


def saved_qwen(full="A changed sentence.", score=-0.10):
    location = {"sentence_index": 0, "start": 2, "end": 5, "evidence_id": 0}
    return {"predicted": {"full": full},
            "selected_candidate": location,
            "trials": [{**location, "status": "valid",
                        "answer": {"mean_token_logprob": score}}]}


def alternative(full, score, status="valid"):
    return {"status": status, "prediction": {"full": full},
            "answer": {"mean_token_logprob": score}}


class MultiLocationSelectionTests(unittest.TestCase):
    def test_margin_keeps_saved_baseline(self):
        old = saved_qwen()
        full, decision = choose(old, [alternative("A different sentence.", -0.085)])
        self.assertEqual(full, old["predicted"]["full"])
        self.assertEqual(decision["reason"], "insufficient_probability_gain")

    def test_clear_score_gain_switches_but_invalid_does_not(self):
        old = saved_qwen()
        new = [alternative("Invalid.", -0.01, "invalid_json"),
               alternative("Another valid sentence.", -0.06)]
        full, decision = choose(old, new)
        self.assertEqual(full, "Another valid sentence.")
        self.assertEqual(decision["selected_trial_index"], 1)
        self.assertEqual(baseline_score(old), -0.10)

    def test_saved_trial_location_must_match(self):
        old = saved_qwen()
        old["trials"][0]["start"] = 1
        with self.assertRaises(ValueError):
            baseline_score(old)

    def test_generation_receives_no_gold_and_splices_once(self):
        old = "Alice works at OldCo."
        location = {"sentence_index": 0, "start": old.index("OldCo"),
                    "end": old.index("OldCo") + len("OldCo"), "evidence_id": 0}
        row = {"id": 1, "source": old, "source_sentences": [old],
               "evidence": "Alice joined NewCo.",
               "evidence_items": ["Alice joined NewCo."],
               "gold": "Alice works at NewCo.", "replacement": "Alice works at NewCo."}
        base = {"predicted": {"full": old, "replacement": old},
                "selected_candidate": None}
        def fake_generate(_model, _tokenizer, source, _location, *_rest):
            self.assertNotIn("gold", source)
            self.assertNotIn("reference_ids", source)
            return {"phrase": "NewCo", "mean_token_logprob": -0.05}, "valid"
        with patch("span_editor.evaluate_multiloc_v38.proposal_pool", return_value=[location]), \
             patch("span_editor.evaluate_multiloc_v38.generate", side_effect=fake_generate):
            result = run_one(row, base, {}, {}, {}, None, None,
                             {"max_input_tokens": 512, "max_target_tokens": 64}, None)
        self.assertEqual(result["selected_full"], "Alice works at NewCo.")
        self.assertTrue(result["selected_exact"])
        self.assertEqual(summarize([result])["paired_gains"], 1)


if __name__ == "__main__":
    unittest.main()
