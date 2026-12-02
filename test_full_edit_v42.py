import json
from pathlib import Path
import tempfile
import unittest

from span_editor.full_edit_v42 import (copy_program, evidence_items, messages,
                                      require_gold_file, require_train_shard,
                                      source_sentences, validate_program)
from span_editor.evaluate_gold_v42 import load_inputs
from span_editor.score_gold_v42 import extract_additions
from span_editor.fuse_experts_v42 import choose


INPUT = ("[0] A plays for Old FC. [1] He won a trophy in 2012. "
         "[CONTEXT] (0) A [HEADER] [COL] Player [COL] Club "
         "[ROW] [COL] A [COL] New FC")


class FullEditV42Test(unittest.TestCase):
    def test_edit_program_copy_and_replacement(self):
        self.assertEqual(source_sentences(INPUT),
                         ["A plays for Old FC.", "He won a trophy in 2012."])
        self.assertEqual(len(evidence_items(INPUT)), 1)
        self.assertEqual(copy_program(INPUT), "[0] [1]")
        self.assertEqual(validate_program(INPUT, "(0) A plays for New FC. [1]"),
                         ("A plays for New FC. He won a trophy in 2012.", "valid"))
        self.assertEqual(validate_program(INPUT, "[1] [0]")[1],
                         "invalid_copy_order_or_index")
        self.assertEqual(validate_program(INPUT, "(4) A plays for New FC. [1]")[1],
                         "invalid_evidence_reference")
        self.assertEqual(validate_program(INPUT, "(0) A plays for New FC (2012). [1]")[1],
                         "valid")

    def test_gold_is_never_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train" / (
                "article_pairs.update.diff.all.text.reference.tfrecords-00007-of-00010")
            train.parent.mkdir()
            train.touch()
            self.assertEqual(require_train_shard(train), 7)
            forbidden = train.with_name(train.name.replace("00007", "00008"))
            forbidden.touch()
            with self.assertRaises(ValueError):
                require_train_shard(forbidden)
            gold = root / "gold_test" / (
                "article_pairs.update.diff.all.text.reference.tfrecords")
            gold.parent.mkdir()
            gold.touch()
            require_gold_file(gold)
            with self.assertRaises(ValueError):
                require_train_shard(gold)

    def test_inference_input_whitelist(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "inputonly.jsonl"
            row = {"row_index": 0, "inputs": INPUT,
                   "normalized_inputs": "A plays for Old FC. He won a trophy in 2012.",
                   "targets": "gold leaked"}
            file.write_text("\n".join(json.dumps({**row, "row_index": i})
                                      for i in range(914)), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_inputs(file)
        self.assertNotIn("gold", str(messages(INPUT)))

    def test_update_rouge_additions_rule(self):
        self.assertEqual(extract_additions("A. B.", "A. New."), "New.")

    def test_fusion_preserves_valid_full_edit(self):
        full = {"normalized_targets": "A plays for New FC.", "status": "valid"}
        local = {"candidates": [{"branch": "table_copy", "status": "valid",
                                 "normalized_targets": "A plays for Wrong FC."}]}
        self.assertEqual(choose(full, local, "A plays for Old FC."),
                         ("A plays for New FC.", "full_edit"))
        full["status"] = "invalid_copy_order_or_index"
        self.assertEqual(choose(full, local, "A plays for Old FC."),
                         ("A plays for Wrong FC.", "table_copy"))


if __name__ == "__main__":
    unittest.main()
