"""Round-trip and rejection tests for the V7 mask representation."""

import re
from pathlib import Path
import tempfile
import unittest

from span_editor.tagger_v7 import predicted_spans
from span_editor.probe_tagger_v7 import covers
from span_editor.train_infiller_v7 import make_examples as make_infill_examples
from span_editor.train_tagger_v7 import make_examples as make_tag_examples
from span_editor.v7_mask import (apply_infills, infill_prompt, infill_target,
                                 masked_sentence, parse_infills, snap_edits)


def offsets(text):
    return [(match.start(), match.end())
            for match in re.finditer(r"\w+|[^\w\s]", text)]


class V7MaskTest(unittest.TestCase):
    def roundtrip(self, old, new):
        edits = snap_edits(old, new, offsets(old))
        spans = [(a, b) for a, b, _ in edits]
        values = [value for _, _, value in edits]
        self.assertEqual(apply_infills(old, spans, values), new)
        target = infill_target(values)
        self.assertEqual(parse_infills("<pad>" + target + "</s>", len(spans)), values)
        self.assertEqual(masked_sentence(old, spans).count("<extra_id_"), len(spans))

    def test_multiple_replacements_preserve_unedited_text(self):
        self.roundtrip("He played for Old Club in 2020.",
                       "He played for New Club in 2021.")

    def test_insert_delete_and_repeated_tokens(self):
        self.roundtrip("The old club won.", "The club won in 2021.")
        self.roundtrip("A B A B", "A C A D")
        self.roundtrip("Club won.", "Club won today.")

    def test_invalid_outputs_are_rejected(self):
        for answer in ("new text", "<extra_id_0>x", "<extra_id_1>x<extra_id_2>",
                       "<extra_id_0>x<extra_id_2>",
                       "<extra_id_0>x<extra_id_1>extra"):
            with self.subTest(answer=answer), self.assertRaises(ValueError):
                parse_infills(answer, 1)
        with self.assertRaises(ValueError):
            apply_infills("abc", [(0, 2), (1, 3)], ["a", "b"])

    def test_prompt_uses_only_inference_fields(self):
        text = infill_prompt("He played for Old Club.",
                             "Transfers [HEADER] [COL] Club [ROW] [COL] New Club",
                             [(14, 22)])
        self.assertIn("<extra_id_0>", text)
        self.assertIn("Club: New Club", text)
        self.assertNotIn("evidence_id", text)

    def test_tagger_and_infiller_use_oof_evidence(self):
        class Pair(dict):
            def sequence_ids(self):
                return self.sides

        class SpanTokenizer:
            def __call__(self, first, second=None, **kwargs):
                first_offsets = offsets(first)
                if second is None:
                    return {"offset_mapping": first_offsets}
                second_offsets = offsets(second)
                result = Pair(input_ids=list(range(len(first_offsets) + len(second_offsets) + 2)),
                              attention_mask=[1] * (len(first_offsets) + len(second_offsets) + 2),
                              offset_mapping=[(0, 0), *first_offsets, (0, 0), *second_offsets])
                result.sides = [None] + [0] * len(first_offsets) + [None] + [1] * len(second_offsets)
                return result

        class InfillTokenizer:
            def __call__(self, text, **kwargs):
                class Value:
                    input_ids = [ord(char) % 100 for char in text]
                return Value()

        row = {"id": 1, "edit_index": 0, "old": "He plays for Old Club.",
               "replacement": "He plays for New Club.", "new_numbers": [],
               "source_sentences": ["He plays for Old Club.", "Other sentence."],
               "evidence_items": ["Club: New Club", "No relevant update"],
               "reference_ids": [0]}
        oof = {1: {"pairs": [{"sentence_index": 0, "evidence_id": 0},
                             {"sentence_index": 1, "evidence_id": 1},
                             {"sentence_index": 0, "evidence_id": 1}]}}
        tag_examples, counts = make_tag_examples([row], oof, SpanTokenizer(), 512, 8)
        self.assertEqual(counts["positive_pairs"], 1)
        self.assertEqual(counts["negative_sentence_pairs"], 1)
        self.assertEqual(counts["negative_same_sentence_pairs"], 1)
        self.assertIn(1, tag_examples[0]["labels"])
        self.assertNotIn(1, tag_examples[1]["labels"])
        self.assertNotIn(1, tag_examples[2]["labels"])
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            file = Path(folder) / "examples.jsonl"
            counts = make_infill_examples([row], oof, SpanTokenizer(),
                                          InfillTokenizer(), file, 8, 10000,
                                          10000, negative_every=1)
            self.assertEqual(counts["positive"], 1)
            self.assertEqual(counts["negative_distractor"], 1)

    def test_predicted_token_group_masks_leading_space(self):
        import torch
        logits = torch.tensor([[4., 0.], [0., 4.], [4., 0.], [0., 4.], [4., 0.]])
        spans = predicted_spans(logits, [(0, 0), (0, 3), (0, 0), (4, 7), (0, 0)],
                                [1, 3], 0.5)
        self.assertEqual(spans, [(0, 3), (3, 7)])
        self.assertTrue(covers([(0, 3), (3, 7)], [(0, 7)]))
        self.assertFalse(covers([(0, 3), (4, 7)], [(0, 7)]))


if __name__ == "__main__":
    unittest.main()
