"""Check that gold-anchor supervision stays out of held candidate pools."""

import unittest

from span_editor.rank_candidates_v22 import silver_reachable, source_hash
from span_editor.train_ranker_v22 import (gold_anchor_candidate,
                                           held_article, prepare)


class Tokenizer:
    def __call__(self, _left, _right, **_kwargs):
        return {"input_ids": [1, 2], "attention_mask": [1, 1]}


class AnchorTrainingTest(unittest.TestCase):
    def setUp(self):
        self.edit = {
            "id": next(i for i in range(1000) if not held_article(i)),
            "sentence_index": 0,
            "source_sentences": ["Ada works for Old Club."],
            "old": "Ada works for Old Club.",
            "replacement": "Ada works for New Club.",
            "evidence_items": ["Ada moved to New Club"],
            "reference_ids": [0],
        }
        self.bad = {"sentence_index": 0, "start": 0, "end": 3,
                    "evidence_id": 0, "origin": "v2"}

    def saved(self, edit):
        return {"id": edit["id"], "edit_index": 0,
                "source_sha256": source_hash(edit), "candidates": [self.bad]}

    def test_anchor_recovers_training_article_without_positive_proposal(self):
        anchor = gold_anchor_candidate(self.edit)
        self.assertIsNotNone(anchor)
        self.assertTrue(silver_reachable(self.edit, anchor))
        examples, held, counts = prepare(
            [self.edit], [self.saved(self.edit)], Tokenizer(), 128,
            gold_anchor=True)
        self.assertEqual(held, [])
        self.assertEqual([row["labels"] for row in examples], [0, 1])
        self.assertEqual(counts["gold_anchor_articles"], 1)
        old_examples, _, _ = prepare(
            [self.edit], [self.saved(self.edit)], Tokenizer(), 128)
        self.assertEqual(old_examples, [])

    def test_no_anchor_enters_held_pool_or_uncited_training(self):
        held_edit = {**self.edit,
                     "id": next(i for i in range(1000) if held_article(i))}
        examples, held, counts = prepare(
            [held_edit], [self.saved(held_edit)], Tokenizer(), 128,
            gold_anchor=True)
        self.assertEqual(examples, [])
        self.assertEqual(held[0][1], [self.bad])
        self.assertEqual(counts.get("gold_anchor_articles", 0), 0)

        uncited = {**self.edit, "reference_ids": []}
        self.assertIsNone(gold_anchor_candidate(uncited))


if __name__ == "__main__":
    unittest.main()
