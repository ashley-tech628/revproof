import unittest

from span_editor.train_t5gemma_v29b import encode_target


class FakeTokenizer:
    bos_token_id = 2
    eos_token_id = 1

    def __call__(self, text, add_special_tokens):
        assert add_special_tokens is False
        return type("Encoded", (), {"input_ids": [42, 43]})()


class V29BTests(unittest.TestCase):
    def test_decoder_labels_have_one_eos_and_no_bos(self):
        self.assertEqual(encode_target(FakeTokenizer(), "changed phrase"), [42, 43, 1])

    def test_empty_target_rejected(self):
        class EmptyTokenizer(FakeTokenizer):
            def __call__(self, text, add_special_tokens):
                return type("Encoded", (), {"input_ids": []})()
        self.assertIsNone(encode_target(EmptyTokenizer(), ""))


if __name__ == "__main__":
    unittest.main()
