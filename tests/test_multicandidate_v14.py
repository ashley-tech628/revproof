import unittest

from span_editor.evaluate_multicandidate_v14 import (
    choose_outputs, exact_splice_reachable, judge_messages, parse_choice,
    proposals_from_attempts)
from span_editor.focused_v13 import answer, view_for
from tests.test_focused_v13 import sample


class MultiCandidateV14Test(unittest.TestCase):
    def test_gold_never_enters_judge_prompt(self):
        row = sample()
        row["gold"] = "SECRET SILVER ANSWER"
        view = view_for(row, 0, 12, 20, [0])
        item = {"answer": answer("New Club")}
        proposals = proposals_from_attempts(row, [view], [item], 160)
        messages = judge_messages(row, [view], proposals)
        self.assertNotIn("SECRET SILVER ANSWER", str(messages))
        self.assertIn("New Club", str(messages))

    def test_choose_second_candidate_without_gold(self):
        row = sample()
        views = [view_for(row, 0, 12, 20, [0]),
                 view_for(row, 0, 12, 20, [0])]
        attempts = [{"answer": answer("Other Club")},
                    {"answer": answer("New Club")}]
        proposals = proposals_from_attempts(row, views, attempts, 160)
        item = {"v2_forced": proposals[0]}
        outputs = choose_outputs(row, item, proposals, 1, 160)
        self.assertFalse(outputs["first_valid"]["scores"]["full_exact"])
        self.assertTrue(outputs["reranked"]["scores"]["full_exact"])

    def test_choice_parser_rejects_unproposed_candidate(self):
        self.assertEqual(parse_choice('{"candidate":1}', [0, 1]), (1, "valid"))
        self.assertEqual(parse_choice('{"candidate":2}', [0, 1]),
                         (None, "invalid_candidate"))
        self.assertEqual(parse_choice('{"candidate":null}', [0, 1]),
                         (None, "abstained"))

    def test_gold_splice_reachability_is_diagnostic_only(self):
        row = sample()
        self.assertTrue(exact_splice_reachable(row, view_for(row, 0, 12, 20, [0])))
        self.assertFalse(exact_splice_reachable(row, view_for(row, 0, 0, 1, [0])))


if __name__ == "__main__":
    unittest.main()
