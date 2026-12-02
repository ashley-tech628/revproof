import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from fruit_data import normalize_fruit
from span_editor.edit5_v8 import evidence_items, parse_edit5, validate_training_row
from span_editor.train_edit5_v8 import prepare, request_stop_at_step, select_train


INPUT = "[0] Ada won in 2020. [1] She lives in Berlin. [CONTEXT] (0) Award | Year | 2021 (1) City | Paris"


class Edit5V8Test(unittest.TestCase):
    def test_official_copy_and_reference_rendering(self):
        answer = "(0) Ada won in 2021. [1]"
        full, audit = parse_edit5(INPUT, answer)
        self.assertEqual(full, "Ada won in 2021. She lives in Berlin.")
        self.assertIsNone(audit["reason"])
        source, gold = normalize_fruit(INPUT, answer)
        row = {"id": 1, "split": "train", "source_dataset": "FRUIT-WIKI",
               "input": INPUT, "target": answer, "source": source, "gold": gold}
        self.assertIsNone(validate_training_row(row))

    def test_multiple_evidence_and_edits(self):
        full, audit = parse_edit5(INPUT, "(0) Ada won in 2021. (1) She lives in Paris.")
        self.assertEqual(full, "Ada won in 2021. She lives in Paris.")
        self.assertEqual(len(audit["edits"]), 2)

    def test_invalid_reference_and_copy_order(self):
        self.assertEqual(parse_edit5(INPUT, "(3) Ada won in 2021.")[1]["reason"],
                         "invalid_evidence_reference")
        self.assertEqual(parse_edit5(INPUT, "(0) (3) Ada won in 2021.")[1]["reason"],
                         "invalid_evidence_reference")
        self.assertEqual(parse_edit5(INPUT, "[1] [0]")[1]["reason"], "invalid_copy_order")

    def test_unsupported_number_abstains(self):
        self.assertEqual(parse_edit5(INPUT, "(0) Ada won in 2024. [1]")[1]["reason"],
                         "new_number_absent_from_cited_evidence")

    def test_edit_without_evidence_abstains(self):
        self.assertEqual(parse_edit5(INPUT, "Ada won in 2021. [1]")[1]["reason"],
                         "edit_without_reference")

    def test_parenthesized_year_does_not_split_evidence(self):
        items = evidence_items("[0] Old. [CONTEXT] (0) Updated (2021) after award. (1) City | Paris")
        self.assertEqual(len(items), 2)
        self.assertIn("(2021)", items[0])

    def test_missing_evidence_id_keeps_later_reference(self):
        inputs = "[0] Old. [CONTEXT] (0) First (2) Third"
        items = evidence_items(inputs)
        self.assertEqual(items, ["First", "", "Third"])
        self.assertIsNone(parse_edit5(inputs, "(2) New.")[1]["reason"])
        self.assertEqual(parse_edit5(inputs, "(1) New.")[1]["reason"],
                         "invalid_evidence_reference")

    def test_parenthesized_year_in_edit_is_preserved(self):
        full, audit = parse_edit5(INPUT, "(0) Ada won (2021). [1]")
        self.assertIsNone(audit["reason"])
        self.assertIn("(2021)", full)

    def test_unreferenced_silver_edit_is_filtered_for_training(self):
        target = "Ada won in 2021. [1]"
        source, gold = normalize_fruit(INPUT, target)
        row = {"id": 1, "split": "train", "source_dataset": "FRUIT-WIKI",
               "input": INPUT, "target": target, "source": source, "gold": gold}
        self.assertEqual(validate_training_row(row), "edit_without_reference")
        full, audit = parse_edit5(INPUT, target, check_numbers=False,
                                  require_reference=False)
        self.assertIsNone(audit["reason"])
        self.assertEqual(full, gold)

    def test_sample_and_encoding_use_all_shards(self):
        class TinyTokenizer:
            def __call__(self, value, **_):
                return type("Encoding", (), {"input_ids": list(range(len(value.split()) + 1))})()

        with TemporaryDirectory(dir=Path(__file__).parent) as folder:
            paths = []
            for shard in range(9):
                path = Path(folder) / f"train_{shard:05d}.jsonl"
                source, gold = normalize_fruit(INPUT, "(0) Ada won in 2021. [1]")
                row = {"id": shard + 1, "split": "train", "source_dataset": "FRUIT-WIKI",
                       "input": INPUT, "target": "(0) Ada won in 2021. [1]",
                       "source": source, "gold": gold}
                path.write_text(json.dumps(row) + "\n", encoding="utf-8")
                paths.append(path)
            rows, ids, population = select_train(paths, 9)
            self.assertEqual(len(ids), 9)
            self.assertEqual(population["total_train_rows"], 9)
            output = Path(folder) / "encoded.jsonl"
            counts = prepare(rows, TinyTokenizer(), output, 100, 100)
            self.assertEqual(counts["encoded"], 9)
            self.assertEqual(len(output.read_text().splitlines()), 9)

    def test_stop_after_step_requests_checkpoint_and_exit(self):
        control = SimpleNamespace(should_save=False, should_training_stop=False)
        request_stop_at_step(SimpleNamespace(global_step=999), control, 1000)
        self.assertFalse(control.should_save)
        request_stop_at_step(SimpleNamespace(global_step=1000), control, 1000)
        self.assertTrue(control.should_save)
        self.assertTrue(control.should_training_stop)


if __name__ == "__main__":
    unittest.main()
