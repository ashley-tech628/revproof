import unittest

from span_editor.evaluate_qwen14_span import (boundary_checks, build_messages,
                                               candidate_view, format_evidence,
                                               parse_answer)


class Qwen14SpanTest(unittest.TestCase):
    def test_candidate_prompt_uses_only_inference_fields(self):
        source = {"source_sentences": ["A played for Old Team."],
                  "evidence_items": ["Team | Player\nNew Team | A", "UNSELECTED"],
                  "gold": "SECRET TARGET"}
        prior = {"candidates": [{"sentence_index": 0, "start": 13, "end": 21,
                                  "evidence_id": 0, "phrase": "New Team"}],
                 "gold_full": "SECRET TARGET"}
        views = candidate_view(source, prior, 8)
        messages = build_messages(source, views)
        prompt = str(messages)
        self.assertIn("<edit>Old Team</edit>", prompt)
        self.assertIn("New Team | A", prompt)
        self.assertNotIn("SECRET TARGET", prompt)
        self.assertNotIn("UNSELECTED", prompt)
        self.assertEqual(parse_answer('{"candidate":0,"replacement":"New Team"}',
                                      views, 120), (0, "New Team", "valid"))

    def test_invalid_and_unchanged_answers(self):
        views = [{"old_span": "Old Team"}]
        self.assertEqual(parse_answer('{"candidate":1,"replacement":"New Team"}',
                                      views, 120)[2], "invalid_candidate")
        self.assertEqual(parse_answer('{"candidate":0,"replacement":"Old Team"}',
                                      views, 120)[2], "unchanged")
        self.assertEqual(parse_answer('{"candidate":null,"replacement":""}',
                                      views, 120)[2], "abstained")

    def test_structured_prompt_omits_v2_suggestion_and_aligns_table(self):
        source = {"evidence_items": ["Season Table [HEADER] [COL] Team [COL] Player "
                                     "[ROW] [COL] New Team [COL] A"]}
        views = [{"marked_sentence": "A plays for <edit>Old Team</edit>.",
                  "evidence_ids": [0], "v2_phrase": "MISLEADING HINT"}]
        prompt = str(build_messages(source, views, "structured"))
        self.assertIn("Team = New Team", prompt)
        self.assertIn("Player = A", prompt)
        self.assertNotIn("MISLEADING HINT", prompt)
        self.assertNotIn("[HEADER]", prompt)
        malformed = "T [HEADER] [COL] A [COL] B [ROW] [COL] value"
        self.assertEqual(format_evidence(malformed), malformed)

    def test_boundary_prompt_and_splice_checks(self):
        source = {"source_sentences": ["Team of the Premier League."],
                  "evidence_items": ["T [HEADER] [COL] Team [ROW] [COL] First League"]}
        prior = {"candidates": [{"sentence_index": 0, "start": 5, "end": 19,
                                  "evidence_id": 0, "phrase": "of the First"}]}
        view = candidate_view(source, prior, 1)[0]
        prompt = str(build_messages(source, [view], "boundary"))
        self.assertIn("Left text, preserved: Team ", prompt)
        self.assertIn("Right text, preserved:  League.", prompt)
        self.assertNotIn("V2 suggestion", prompt)
        self.assertEqual(boundary_checks(view, "First"), ["missing_connector"])
        self.assertEqual(boundary_checks(view, "of the First "), [])
        duplicate = {"old_span": "Malines", "left": "Archdiocese of ",
                     "right": "-Brussels"}
        self.assertEqual(boundary_checks(duplicate, "Mechelen–Brussels"),
                         ["repeated_right_boundary"])


if __name__ == "__main__":
    unittest.main()
