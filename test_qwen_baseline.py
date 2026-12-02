import unittest
from span_editor.evaluate_qwen_baseline import build_prompt, parse_answer


class BaselineTest(unittest.TestCase):
    def test_input_whitelist_and_predicted_sentences(self):
        source = {'source_sentences': ['old first', 'old second'],
                  'evidence_items': ['evidence one', 'evidence two'],
                  'gold': 'SECRET GOLD', 'reference_ids': [1]}
        prior = {'ranked_pairs': [{'sentence_index': 1, 'evidence_id': 0}],
                 'gold_full': 'SECRET GOLD'}
        prompt, allowed, refs = build_prompt(source, prior, 'predicted_sentence')
        self.assertEqual(allowed, [1])
        self.assertEqual(refs, [0])
        self.assertIn('old second', prompt)
        self.assertNotIn('old first', prompt)
        self.assertNotIn('SECRET GOLD', prompt)
        self.assertNotIn('evidence two', prompt)
        full, allowed, _ = build_prompt(source, prior, 'all_sentences')
        self.assertEqual(allowed, [0, 1])
        self.assertIn('old first', full)

    def test_parse_rejects_unavailable_or_malformed_output(self):
        self.assertEqual(parse_answer('{"sentence_index": 1, "sentence": "Updated."}', [1]), (1, 'Updated.', 'valid'))
        self.assertEqual(parse_answer('{"sentence_index": 0, "sentence": "x"}', [1])[2], 'invalid_fields')
        self.assertEqual(parse_answer('{"sentence_index": null, "sentence": ""}', [1])[2], 'abstained')
        self.assertEqual(parse_answer('not json', [1])[2], 'invalid_json')


if __name__ == '__main__':
    unittest.main()
