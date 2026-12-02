"""Round-trip and input-isolation checks for multi-span editing."""

import json
from pathlib import Path
import tempfile
import unittest

from span_editor.train_editor_v6 import make_examples
from span_editor.v6_plan import (apply_edits, evidence_view, gold_plan,
                                 parse_plan, plan_prompt, serialize)


class TinyTokenizer:
    def __call__(self, text, add_special_tokens=True, truncation=False):
        class Encoded:
            input_ids = [ord(char) % 100 for char in text]
        return Encoded()


class V6Test(unittest.TestCase):
    def test_two_fact_changes_and_exact_copy(self):
        old = "He plays for Wests Tigers in the 2020 league."
        new = "He plays for Penrith Panthers in the 2021 championship."
        plan = gold_plan(old, new, 2)
        self.assertEqual(len(plan["edits"]), 2)
        self.assertEqual(apply_edits(old, plan), new)
        self.assertEqual(parse_plan(serialize(plan), old, 2)[1], new)
        self.assertEqual(parse_plan(serialize(plan), old, [1, 2])[1], new)
        self.assertEqual(old[:plan["edits"][0]["s"]], "He plays for ")

    def test_insertion_deletion_and_wrong_evidence_rejected(self):
        for old, new in (("The club won.", "The club won in 2020."),
                         ("The old club won.", "The club won."),
                         ("A B A B", "A C A D")):
            with self.subTest(old=old):
                plan = gold_plan(old, new, 0)
                self.assertEqual(apply_edits(old, plan), new)
                self.assertEqual(parse_plan(serialize(plan), old, 0)[1], new)
                self.assertIsNone(parse_plan(serialize(plan), old, 1)[0])
        plan = gold_plan("Old club", "New club", 0)
        plan["edits"][0]["old"] = "Wrong"
        self.assertIsNone(parse_plan(serialize(plan), "Old club", 0)[0])

    def test_table_prompt_and_training_target(self):
        evidence = ("Transfers [HEADER] [COL] 2020 Club [COL] 2021 Club "
                    "[ROW] [COL] Wests Tigers [COL] Penrith Panthers")
        row = {"id": 1, "edit_index": 0,
               "source_sentences": ["He plays for Wests Tigers."],
               "old": "He plays for Wests Tigers.",
               "replacement": "He plays for Penrith Panthers.",
               "reference_ids": [0], "evidence_items": [evidence],
               "new_numbers": []}
        self.assertIn("2021 Club: Penrith Panthers", evidence_view(evidence))
        self.assertIn("Old sentence: He plays for Wests Tigers.", plan_prompt(row, 0, 0))
        self.assertNotIn("He plays for Penrith Panthers.\nNext:", plan_prompt(row, 0, 0))
        row["evidence_items"].append("Other club: Penrith Youth")
        self.assertIn("Evidence (1): Other club", plan_prompt(row, 0, [1, 0]))
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            path = Path(folder) / "encoded.jsonl"
            counts = make_examples([row], {1: {"pairs": [
                {"sentence_index": 0, "evidence_id": 1},
                {"sentence_index": 0, "evidence_id": 0}]}},
                                   TinyTokenizer(), path, 12, 3, 4096, 4096)
            self.assertEqual(counts["positive"], 1)
            self.assertEqual(counts["with_distractor"], 1)
            self.assertEqual(len(json.loads(path.read_text().strip())["labels"]),
                             len(serialize(gold_plan(row["old"], row["replacement"], 0))))


if __name__ == "__main__":
    unittest.main()
