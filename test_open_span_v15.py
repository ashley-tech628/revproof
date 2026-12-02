import unittest

from span_editor.evaluate_open_span_v15 import parse_patch, prompt
from span_editor.evaluate_v2 import inference_view


def sample():
    return {"id": 1, "source": "A plays for Old Club team.",
            "source_sentences": ["A plays for Old Club team."],
            "evidence_items": ["Team [HEADER] [COL] Player [COL] Club "
                               "[ROW] [COL] A [COL] New Club"],
            "gold": "A plays for New Club team."}


def source_row():
    row = sample()
    row["evidence"] = "(0) " + row["evidence_items"][0]
    return row


def prior():
    return {"candidates": [{"sentence_index": 0, "start": 0, "end": 1,
                            "evidence_id": 0, "infiller_evidence_ids": [0],
                            "phrase": "Wrong suggestion"}],
            "ranked_pairs": [{"sentence_index": 0, "evidence_id": 0}]}


class OpenSpanV15Test(unittest.TestCase):
    def test_prompt_keeps_gold_out_and_allows_other_span(self):
        row = source_row()
        row["gold"] = "SECRET GOLD"
        messages, ids = prompt(inference_view(row), prior(), 1, 3)
        self.assertEqual(ids, [0])
        content = str(messages)
        self.assertNotIn("SECRET GOLD", content)
        self.assertNotIn("Wrong suggestion", content)
        self.assertIn("may be too narrow", content)

    def test_valid_patch_outside_locator_hint(self):
        source = inference_view(source_row())
        raw = ('{"sentence_index":0,"old_span":"Old Club",'
               '"new_span":"New Club","evidence_ids":[0]}')
        patch, status = parse_patch(raw, source, [0], 160)
        self.assertEqual(status, "valid")
        self.assertEqual((patch["start"], patch["end"]), (12, 20))

    def test_rejects_unshown_evidence_and_fabricated_number(self):
        source = inference_view(source_row())
        raw = ('{"sentence_index":0,"old_span":"Old Club",'
               '"new_span":"New Club","evidence_ids":[1]}')
        self.assertEqual(parse_patch(raw, source, [0], 160)[1],
                         "invalid_evidence_ids")
        raw = ('{"sentence_index":0,"old_span":"Old Club",'
               '"new_span":"Club 2040","evidence_ids":[0]}')
        self.assertEqual(parse_patch(raw, source, [0], 160)[1],
                         "new_number_absent_from_context")

    def test_rejects_nonunique_old_span(self):
        source = inference_view(source_row())
        source["source_sentences"] = ["Old Club beat Old Club."]
        raw = ('{"sentence_index":0,"old_span":"Old Club",'
               '"new_span":"New Club","evidence_ids":[0]}')
        self.assertEqual(parse_patch(raw, source, [0], 160)[1],
                         "old_span_not_unique")


if __name__ == "__main__":
    unittest.main()
