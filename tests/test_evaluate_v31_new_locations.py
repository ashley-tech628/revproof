import unittest

from span_editor.evaluate_v31_new_locations import choose_new, summary


def loc(i, origin):
    return {"origin": origin, "sentence_index": i, "start": 1,
            "end": 3, "evidence_id": 0}


class V31Tests(unittest.TestCase):
    def test_fixed_portfolio_excludes_completed_locations(self):
        qwen = {"selected_candidate": loc(0, "v2")}
        v28 = {"new_trials": [{"candidate": loc(1, "v2")} ]}
        pool = [loc(0, "v2"), loc(1, "v2"), loc(2, "v2"),
                loc(3, "v30_lexical_pair"), loc(4, "v30_lexical_pair"),
                {**loc(5, "v30_boundary_expansion"), "parent_rank": 0},
                {**loc(6, "v30_boundary_expansion"), "parent_rank": 1}]
        chosen = choose_new(qwen, v28, {"augmented_candidates": pool}, 6)
        self.assertEqual({c["sentence_index"] for c in chosen}, {2, 3, 4, 5, 6})
        self.assertEqual(chosen[0]["origin"], "v30_lexical_pair")

    def test_union_gain_count(self):
        rows = [{"baseline_union_exact": True, "union_exact": True,
                 "baseline_tested_silver_reachable": True,
                 "tested_silver_reachable": True, "new_trials": []},
                {"baseline_union_exact": False, "union_exact": True,
                 "baseline_tested_silver_reachable": False,
                 "tested_silver_reachable": True, "new_trials": []}]
        report = summary(rows, 100, 6)
        self.assertEqual(report["new_exact_beyond_v28"], 1)


if __name__ == "__main__":
    unittest.main()
