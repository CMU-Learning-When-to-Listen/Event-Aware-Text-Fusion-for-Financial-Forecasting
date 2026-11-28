"""CPU-only chunk coverage and pooling checks; no model/tokenizer required."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('encoder', Path(__file__).resolve().parents[1] / 'scripts/encode_fed_qwen_chunks.py')
encoder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(encoder)


class CoverageTests(unittest.TestCase):
    def test_boundaries_and_tail(self):
        for length in (1, 1023, 1024, 1025, 2048, 2049):
            tokens = list(range(length))
            parts = encoder.chunks(tokens, 1024)
            self.assertEqual([x for part in parts for x in part], tokens)
            self.assertEqual(sum(map(len, parts)), length)
            self.assertEqual(len(parts), (length+1023)//1024)
            self.assertEqual(len(parts[-1]), (length-1)%1024+1)

    def test_invalid_chunks(self):
        for tokens, size in (([], 1024), ([1], 0)):
            with self.assertRaises(ValueError):
                encoder.chunks(tokens, size)

    def test_left_padding_pool(self):
        import torch
        hidden = torch.arange(24).reshape(2, 4, 3)
        mask = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 1]])
        self.assertTrue(torch.equal(encoder.last_token_pool(hidden, mask), hidden[:, -1]))
        # Also checks that the implementation finds a nonpadding position.
        mask[0] = torch.tensor([1, 1, 0, 0])
        self.assertTrue(torch.equal(encoder.last_token_pool(hidden, mask)[0], hidden[0, 1]))
        with self.assertRaises(ValueError):
            encoder.last_token_pool(hidden, torch.zeros_like(mask))


if __name__ == '__main__':
    unittest.main()
