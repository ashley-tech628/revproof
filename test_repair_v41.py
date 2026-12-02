"""Tests for the reversible local repair and article-level split."""

import json
import unittest

from span_editor.repair_v41 import apply_answer, minimal_patch
from span_editor.train_repair_v41 import split_id


class RepairTests(unittest.TestCase):
    def test_replace_stale_loan_and_keep_other_clauses(self):
        draft = "Alex plays for Club B on loan from Club A and has 12 caps."
        target = "Alex plays for Club B and has 12 caps."
        patch = minimal_patch(draft, target)
        self.assertEqual(apply_answer(json.dumps(patch), draft,
                                      "Alex joined Club B permanently."),
                         (target, "replaced"))

    def test_insert_value_and_repeated_text(self):
        for draft, target in (("A plays for B.", "A now plays for B."),
                              ("A A moved to B.", "A A moved to C.")):
            patch = minimal_patch(draft, target)
            self.assertIsNotNone(patch)
            self.assertEqual(apply_answer(patch, draft, "A now moved to C."),
                             (target, "replaced"))

    def test_keep_and_fail_closed(self):
        self.assertEqual(minimal_patch("Already right.", "Already right."),
                         {"decision": "KEEP"})
        self.assertEqual(apply_answer('{"decision":"KEEP"}', "right", "evidence"),
                         ("right", "keep"))
        self.assertEqual(apply_answer('{"decision":"REPLACE","old":"x","new":"9"}',
                                      "x", "Year 8"), ("x", "unsupported_number"))
        self.assertEqual(apply_answer('{"decision":"REPLACE","old":"A","new":"B"}',
                                      "A A", "evidence"), ("A A", "invalid_quote"))

    def test_split_is_stable(self):
        self.assertEqual(split_id(123456), split_id(123456))
        self.assertIn(split_id(123456), {"train", "held"})


if __name__ == "__main__":
    unittest.main()
