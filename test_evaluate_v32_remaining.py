import unittest

from span_editor.evaluate_v32_remaining import (
    baseline_fulls, choose_remaining, novel_chars, summary,
)


def loc(i, origin="v28_pool", start=1, end=3, evidence=0):
    return {"sentence_index": i, "start": start, "end": end,
            "evidence_id": evidence, "origin": origin}


class V32Tests(unittest.TestCase):
    def test_new_locations_exclude_all_prior_attempts(self):
        qwen = {"selected_candidate": loc(0)}
        v28 = {"new_trials": [{"candidate": loc(1)}]}
        v31 = {"new_trials": [{"candidate": loc(2)}]}
        pool = [loc(i) for i in range(3)] + [
            loc(3, "v30_lexical_pair"), loc(4, "v30_lexical_pair"),
            loc(5, "v30_boundary_expansion", 0, 8),
            loc(6, "v30_boundary_expansion", 0, 8), loc(7)]
        chosen = choose_remaining(qwen, v28, {"augmented_candidates": pool}, v31)
        self.assertEqual({c["sentence_index"] for c in chosen}, {3, 4, 5, 6, 7})
        self.assertEqual(chosen[0]["origin"], "v30_lexical_pair")

    def test_wider_span_gets_novelty_credit(self):
        tested = [loc(0, start=2, end=5)]
        self.assertEqual(novel_chars(loc(0, start=0, end=8), tested), 5)
        self.assertEqual(novel_chars(loc(0, start=2, end=5), tested), 0)

    def test_union_and_summary(self):
        prior = {"baseline_fulls": ["wrong"],
                 "new_trials": [{"full": "gold"}, {"full": None}]}
        self.assertEqual(baseline_fulls(prior), ["wrong", "gold"])
        result = summary([{"v31_union_exact": False, "v32_union_exact": True,
                           "new_trials": [{"status": "valid"}]}], 100, 8)
        self.assertEqual(result["new_exact_beyond_v31"], 1)
        self.assertEqual(result["new_trials"], 1)


if __name__ == "__main__":
    unittest.main()
