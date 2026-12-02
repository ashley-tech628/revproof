"""V9 provenance, copy and abstention regression checks."""

import unittest
from pathlib import Path
import tempfile

from span_editor.evaluate_v9 import first_valid
from span_editor.train_v9 import negative_evidence, positive_example, prepare
from span_editor.v2_data import extract
from span_editor.v9_plan import (evidence_slots, gold_template, prompt, realize,
                                 render, table_cells)


def raw_example():
    old = "José joined Example FC in 2018."
    new = "José joined Example FC in 2020."
    second = "The club was founded in 1901."
    return {"id": 1, "split": "train", "source_dataset": "FRUIT-WIKI",
            "input": (f"[0] {old} [1] {second} [CONTEXT] "
                      "(0) Rival FC roster: José joined in 2021. "
                      "(1) Example FC roster: José joined in 2020."),
            "target": f"(1) {new} [1]",
            "source": f"{old} {second}", "gold": f"{new} {second}"}


class V9Test(unittest.TestCase):
    def test_numeric_copy_and_local_render(self):
        row, reason = extract(raw_example())
        self.assertIsNone(reason)
        slots = evidence_slots(row["evidence_items"][1])
        answer, selected = gold_template(row["new_span"], row["old_span"], slots)
        self.assertIsNotNone(selected)
        self.assertIn("{V", answer)
        phrase, used, failure = realize(answer, slots, row["old_span"],
                                        row["evidence_items"][1])
        self.assertIsNone(failure)
        self.assertEqual(phrase, "2020")
        self.assertEqual(used["value"], "2020")
        self.assertEqual(render(row, row["edit_index"], row["span_start"],
                                row["span_end"], phrase), row["gold"])

    def test_table_field_is_explicit(self):
        item = "Season [HEADER] [COL] Winner [COL] Runner-up [ROW] [COL] Ada [COL] Bea"
        cells = table_cells(item)
        self.assertEqual(cells, [(0, "Winner", "Ada"), (0, "Runner-up", "Bea")])
        slots = evidence_slots(item)
        self.assertEqual([(s["column"], s["value"]) for s in slots],
                         [("Winner", "Ada"), ("Runner-up", "Bea")])
        text = prompt(["Bea won."], 0, 0, 3, 0, item, slots)
        self.assertIn("column=Winner | value=Ada", text)
        self.assertNotIn("Bea won.\nAnswer", text)
        phrase, used, failure = realize("EDIT: {V0}", slots, "Bea", item)
        self.assertEqual((phrase, failure, used["column"]), ("Ada", None, "Winner"))

    def test_unavailable_or_invented_value_rejected(self):
        slots = evidence_slots("José joined in 2020")
        self.assertEqual(realize("EDIT: {V99}", slots, "2018", "José joined in 2020")[2],
                         "unknown_slot")
        self.assertEqual(realize("EDIT: 2022", slots, "2018", "José joined in 2020")[2],
                         "new_number_absent_from_evidence")
        self.assertEqual(realize("EDIT: 2020", slots, "2018", "José joined in 2020")[2],
                         "new_number_not_copied_from_field")
        self.assertEqual(realize("KEEP", slots, "2018", "José joined in 2020")[2],
                         "keep")

    def test_training_uses_reference_and_oof_distractor(self):
        row, _ = extract(raw_example())
        positive, failure = positive_example(row, 1, 100, 24)
        self.assertIsNone(failure)
        self.assertIn("{V", positive[1])
        proposals = [{"sentence_index": 0, "evidence_id": 0},
                     {"sentence_index": 0, "evidence_id": 1}]
        self.assertEqual(negative_evidence(row, proposals, 1, row["new_span"]), 0)

    def test_ranker_fails_closed(self):
        base = {"rank_score": 1.0, "pair_rank": 0, "span_rank": 0,
                "selector_probability": 0.7, "score_above_null": 0.2}
        self.assertIsNone(first_valid([{**base, "reason": "keep"}]))
        self.assertIsNotNone(first_valid([{**base, "reason": None}]))
        self.assertIsNone(first_valid([{**base, "reason": None}], 0.8, 0.0))

    def test_end_to_end_preparation_with_oof_distractor(self):
        class Encoded:
            def __init__(self, text):
                self.input_ids = [ord(char) for char in text]

        class Tokenizer:
            def __call__(self, text, **_):
                return Encoded(text)

        row, _ = extract(raw_example())
        oof = {row["id"]: {"pairs": [
            {"sentence_index": 0, "evidence_id": 0},
            {"sentence_index": 0, "evidence_id": 1}]}}
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            path = Path(folder) / "encoded.jsonl"
            counts = prepare([row], oof, Tokenizer(), path, 3000, 100,
                             100, 24, True, negative_every=1)
            self.assertEqual(counts["positive"], 1)
            self.assertEqual(counts["copy_positive"], 1)
            self.assertEqual(counts["negative"], 1)
            self.assertEqual(len(path.read_text().splitlines()), 6)


if __name__ == "__main__":
    unittest.main()
