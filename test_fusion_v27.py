import unittest

from span_editor.fusion_v27 import (candidate, copy_phrases, parse_t5,
                                    rank_text, selected_location, train_group)


def row():
    return {"id": 1, "source_sentences": ["A was born in 1980."],
            "source": "A was born in 1980.", "gold": "A was born in 1982.",
            "evidence_items": ["A: date of birth 1982; date of death 2020"],
            "reference_ids": [0], "edit_index": 0, "span_start": 14,
            "span_end": 18, "old": "A was born in 1980.",
            "new_span": "1982"}


class FusionV27Test(unittest.TestCase):
    def test_splice_and_triplet(self):
        r = row()
        loc = {"sentence_index": 0, "start": 14, "end": 18,
               "evidence_id": 0}
        c = candidate(r, loc, "1982", "copy")
        self.assertEqual(c["full"], r["gold"])
        self.assertIn("New evidence", rank_text(r, c))
        self.assertIn("Proposed sentence", rank_text(r, c))

    def test_inference_never_needs_target(self):
        r = row()
        r.pop("gold")
        r.pop("new_span")
        loc = {"sentence_index": 0, "start": 14, "end": 18,
               "evidence_id": 0}
        self.assertEqual(candidate(r, loc, "1982", "copy")["full"],
                         "A was born in 1982.")
        self.assertIn("1982", copy_phrases(r, loc, 4))

    def test_parse_full_sentence_and_json(self):
        old = row()["old"]
        self.assertEqual(parse_t5("A was born in 1982.", old, 14, 18), "1982")
        self.assertEqual(parse_t5('{"replacement":"1982"}', old, 14, 18), "1982")
        self.assertIsNone(parse_t5("1980", old, 14, 18))

    def test_qwen_location_and_train_group(self):
        loc = {"sentence_index": 0, "start": 14, "end": 18,
               "evidence_id": 0}
        self.assertEqual(selected_location({"selected_candidate": loc}), loc)
        group = train_group(row())
        self.assertIsNotNone(group)
        self.assertEqual(group[0]["full"], row()["gold"])
        self.assertTrue(all(c["full"] != row()["gold"] for c in group[1:]))


if __name__ == "__main__":
    unittest.main()
