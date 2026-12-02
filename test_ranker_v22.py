import unittest
from unittest.mock import patch
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from span_editor.propose_train_v22 import propose_one, select_ranker_edits
from span_editor.rank_candidates_v22 import (candidate_text, silver_reachable,
                                               source_hash, trainable_negative)
from span_editor.train_ranker_v22 import held_article, prepare


class FakeTokenizer:
    def __call__(self, left, right, **_):
        return {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]}


class RankerV22Test(unittest.TestCase):
    def setUp(self):
        old = "Ada works for Old Club."
        self.edit = {"id": 123, "edit_index": 0,
                     "source_sentences": [old, "Another sentence."],
                     "evidence_items": ["Ada moved to New Club", "Ada at Old Club"],
                     "reference_ids": [0],
                     "replacement": "Ada works for New Club."}
        self.good = {"sentence_index": 0, "start": 14, "end": 22,
                     "evidence_id": 0, "origin": "v2"}

    def test_label_requires_cited_reconstructable_location(self):
        self.assertTrue(silver_reachable(self.edit, self.good))
        self.assertFalse(silver_reachable(self.edit, {**self.good, "evidence_id": 1}))
        self.assertFalse(trainable_negative(self.edit, {**self.good, "evidence_id": 1}))
        self.assertFalse(silver_reachable(self.edit, {**self.good, "sentence_index": 1,
                                                       "start": 0, "end": 7}))
        self.assertFalse(trainable_negative({**self.edit, "multi_edit_article": True},
                                            {**self.good, "sentence_index": 1,
                                             "start": 0, "end": 7}))
        self.assertFalse(silver_reachable(self.edit, {**self.good, "start": 0,
                                                       "end": 3}))

    def test_inference_text_excludes_target(self):
        left, right = candidate_text(self.edit, self.good)
        self.assertIn("[EDIT] Old Club [/EDIT]", left)
        self.assertIn("New Club", right)
        self.assertNotIn(self.edit["replacement"], left + right)
        with self.assertRaises(ValueError):
            candidate_text(self.edit, {**self.good, "end": 500})

    def test_article_split_and_alignment(self):
        self.assertEqual(held_article(123), held_article(123))
        saved = {"id": 123, "edit_index": 0,
                 "source_sha256": source_hash(self.edit),
                 "candidates": [self.good, {**self.good, "start": 0, "end": 3}]}
        examples, held, counts = prepare([self.edit], [saved], FakeTokenizer(), 128)
        self.assertEqual(len(examples) + len(held), 1 if held else 2)
        self.assertEqual(counts.get("train_positive", 0) +
                         counts.get("held_first_reachable", 0), 1)
        with self.assertRaises(ValueError):
            prepare([self.edit], [{**saved, "source_sha256": "wrong"}],
                    FakeTokenizer(), 128)

    def test_proposals_do_not_read_silver_target(self):
        pair = {"sentence_index": 0, "evidence_id": 0,
                "selector_probability": 0.9}
        span = {"sentence_index": 0, "start": 14, "end": 22,
                "score_above_null": 2.0}
        def inspect_source(_model, _tokenizer, source, _torch, **_):
            self.assertIn("(0) Ada moved to New Club", source["evidence"])
            self.assertIn("(1) Ada at Old Club", source["evidence"])
            self.assertNotIn(self.edit["replacement"], source["evidence"])
            return [pair]
        with (patch("span_editor.propose_train_v22.rank_pairs",
                    side_effect=inspect_source),
              patch("span_editor.propose_train_v22.locate_sentence_candidates",
                    return_value=[span]),
              patch("span_editor.propose_train_v22.locate_pairs",
                    return_value=[{**span, "evidence_id": 0}])):
            args = (None,) * 7 + (384, 384, 512, 4)
            first = propose_one(self.edit, *args)
            changed = {**self.edit, "replacement": "unrelated silver target",
                       "reference_ids": [1]}
            second = propose_one(changed, *args)
        self.assertEqual(first, second)
        self.assertEqual(first["candidates"][0]["origin"], "v2")

    def test_ranker_articles_exclude_base_model_training(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "train.jsonl"
            with path.open("w", encoding="utf-8") as stream:
                for identifier in (1, 2, 3, 4, 4):
                    stream.write(json.dumps({"id": identifier,
                        "sentence_index": 0, "split": "train",
                        "source_dataset": "FRUIT-WIKI-sentence-v10"}) + "\n")
            with (patch("span_editor.propose_train_v22.load_v2",
                        return_value=[{"id": 1}]),
                  patch("span_editor.propose_train_v22.select_training",
                        return_value=[{"id": 2}])):
                selected = select_ranker_edits(path, path, 2)
            self.assertEqual({x["id"] for x in selected}, {3, 4})
            self.assertEqual(len(selected), 2)


if __name__ == "__main__":
    unittest.main()
