import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

from span_editor.v2_augmentation import (field_candidates, serialize_fields,
                                         short_expanded_windows, editor_prompt)
from span_editor.train_v12 import prepare


class AugmentationTests(unittest.TestCase):
    def test_windows_reconstruct_insertions_and_replacements(self):
        for old, new in [('She scored 3 goals.', 'She scored 5 goals.'),
                         ('She joined the club.', 'She joined the new club.')]:
            windows = short_expanded_windows(old, new)
            self.assertTrue(windows)
            for left, right, target in windows:
                self.assertEqual(old[:left] + target + old[right:], new)

    def test_field_negatives_and_ambiguous_values(self):
        item = 'Match [HEADER] [COL] Year [COL] Goals [ROW] [COL] 2020 [COL] 5'
        self.assertIn('Goals: 5', serialize_fields(item))
        self.assertEqual([x['label'] for x in field_candidates(item, '5')], [0, 1])
        ambiguous = 'T [HEADER] [COL] A [COL] B [ROW] [COL] 5 [COL] 5'
        self.assertEqual(field_candidates(ambiguous, '5'), [])
        self.assertEqual(serialize_fields('plain evidence'), 'plain evidence')

    def test_train_prepare_uses_same_field_prompt_and_numeric_sampling(self):
        row = {'id': 1, 'sentence_index': 0, 'old': 'Goals were 3.',
               'replacement': 'Goals were 5.', 'source_sentences': ['Goals were 3.'],
               'reference_ids': [0], 'numeric': True,
               'evidence_items': ['T [HEADER] [COL] Goals [ROW] [COL] 5']}
        prompts = []
        def fake_encode(tokenizer, question, target, max_input, max_target):
            prompts.append(question)
            return {'input_ids': [1], 'labels': [2]}
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'data.jsonl'
            with patch('span_editor.train_v12.encode', fake_encode):
                counts = prepare([row], None, path, 1024, 192, 240)
            self.assertEqual(len(path.read_text().splitlines()), counts['encoded_windows'])
            self.assertEqual(counts['encoded_windows'], 3 * len(prompts))
        self.assertIn('Goals: 5', prompts[0])
        self.assertEqual(prompts[0], editor_prompt(row, 0, 0, *short_expanded_windows(row['old'], row['replacement'])[0][:2]))


if __name__ == '__main__':
    unittest.main()
