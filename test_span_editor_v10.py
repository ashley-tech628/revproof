"""Tests for full-corpus extraction and paired sentence-level evaluation."""

import unittest
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile

from span_editor.evaluate_v10 import candidate_pairs, evidence_for_pair, prediction
from span_editor.full_edits_v10 import extract_article, prompt, training_evidence
from span_editor.train_v10 import prepare, select_rows


def article():
    old = ["Ada joined North FC in 2018.", "She scored 3 goals.",
           "Her coach was Rowan."]
    new = ["Ada joined East FC in 2020.", "She scored 5 goals.", old[2]]
    return {"id": 7, "split": "train", "source_dataset": "FRUIT-WIKI",
            "input": (" ".join(f"[{i}] {s}" for i, s in enumerate(old)) +
                      " [CONTEXT] (0) East FC roster: Ada joined in 2020. "
                      "(1) East FC statistics: Ada scored 5 goals. "
                      "(2) West FC roster: Ada joined in 2022."),
            "target": f"(0) {new[0]} (1) {new[1]} [2]",
            "source": " ".join(old), "gold": " ".join(new)}


class FullEditsV10Test(unittest.TestCase):
    def test_recovers_adjacent_edits_and_copies_other_sentence(self):
        edits, counts = extract_article(article())
        self.assertEqual(counts["kept_edits"], 2)
        self.assertTrue(all(edit["multi_edit_article"] for edit in edits))
        self.assertEqual([edit["reference_ids"] for edit in edits], [[0, 1], [0, 1]])
        self.assertEqual([edit["replacement"] for edit in edits],
                         ["Ada joined East FC in 2020.", "She scored 5 goals."])

    def test_rejects_novel_number_not_in_cited_evidence(self):
        row = article()
        row["target"] = row["target"].replace("2020", "2024")
        row["gold"] = row["gold"].replace("2020", "2024")
        edits, counts = extract_article(row)
        self.assertEqual(len(edits), 1)
        self.assertEqual(counts["new_number_absent_from_cited_evidence"], 1)

    def test_prompt_does_not_include_gold_or_references(self):
        edit = extract_article(article())[0][0]
        evidence = training_evidence(edit)
        text = prompt(edit["source_sentences"], edit["sentence_index"], evidence)
        self.assertIn("Old sentence: Ada joined North FC", text)
        self.assertNotIn("Ada joined East FC in 2020.\nRevised sentence:", text)
        self.assertNotIn("reference_ids", text)

    def test_paired_predictions_copy_untouched_sentence(self):
        row = {"source": "Old. Kept.", "gold": "New. Kept.",
               "source_sentences": ["Old.", "Kept."],
               "old": "Old.", "replacement": "New.", "edit_index": 0}
        self.assertTrue(prediction(row, 0, "New.")["scores"]["full_exact"])
        self.assertEqual(prediction(row, None, None)["full"], "Old. Kept.")
        pairs = candidate_pairs({"ranked_pairs": [
            {"sentence_index": 0, "evidence_id": 1},
            {"sentence_index": 0, "evidence_id": 1},
            {"sentence_index": 1, "evidence_id": 1}]}, 2)
        self.assertEqual(len(pairs), 2)
        source = {"evidence_items": ["first", "second"]}
        self.assertEqual(evidence_for_pair(source, pairs, pairs[0], "single"),
                         ["second"])
        self.assertEqual(evidence_for_pair(source, pairs, pairs[0], "paired"),
                         ["second"])
        other_sentence = [{"sentence_index": 0, "evidence_id": 1},
                          {"sentence_index": 0, "evidence_id": 0}]
        self.assertEqual(evidence_for_pair(source, other_sentence,
                                           other_sentence[0], "paired"),
                         ["second", "first"])

    def test_training_preparation_counts_distinct_edits(self):
        edits = extract_article(article())[0]
        class Tokenizer:
            def __call__(self, text, **kwargs):
                return SimpleNamespace(input_ids=list(range(1, len(text.split()) + 1)))
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            root = Path(folder)
            source = root / "train.jsonl"
            source.write_text("\n".join(json.dumps(row) for row in edits) + "\n",
                              encoding="utf-8")
            selected = select_rows(source, 10)
            self.assertEqual(len(selected), 2)
            counts = prepare(selected, Tokenizer(), root / "encoded.jsonl", 200, 100)
            self.assertEqual(counts["encoded"], 2)
            self.assertEqual(counts["numeric"], 2)


if __name__ == "__main__":
    unittest.main()
