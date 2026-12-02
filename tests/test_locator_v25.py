import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from span_editor.train_locator_v16 import select_training, short_v10_eligible


def edit(identifier, sentence_index=0):
    old = "Ada works for Old Club."
    return {"id": identifier, "split": "train",
            "source_dataset": "FRUIT-WIKI-sentence-v10",
            "sentence_index": sentence_index,
            "source_sentences": [old] * (sentence_index + 1),
            "old": old, "replacement": "Ada works for New Club.",
            "evidence_items": ["Ada moved to New Club"],
            "reference_ids": [0]}


class MatchedLocatorSelectionTest(unittest.TestCase):
    def test_short_selection_is_article_disjoint_and_cited(self):
        self.assertTrue(short_v10_eligible(edit(2)))
        self.assertFalse(short_v10_eligible({**edit(2), "reference_ids": []}))
        long_edit = {**edit(4), "replacement": "Ada works for " + "New " * 40 + "Club."}
        self.assertFalse(short_v10_eligible(long_edit))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "train.jsonl"
            with path.open("w", encoding="utf-8") as stream:
                for row in (edit(1), edit(2), edit(2, 1), edit(3), long_edit):
                    stream.write(json.dumps(row) + "\n")
            with (patch("span_editor.train_locator_v16.load_v2",
                        return_value=[{"id": 1}]),
                  patch("span_editor.train_locator_v16.ranked",
                        side_effect=lambda rows: rows)):
                selected = select_training(path, path, 1, 2, short_v10=True)
            self.assertEqual(len(selected), 3)
            self.assertEqual({row["id"] for row in selected}, {1, 2, 3})


if __name__ == "__main__":
    unittest.main()
