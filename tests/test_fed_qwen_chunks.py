"""CPU-only chunk coverage and pooling checks; no model/tokenizer required."""
import importlib.util
import hashlib
import json
import tempfile
from unittest import mock
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('encoder', Path(__file__).resolve().parents[1] / 'scripts/encode_fed_qwen_chunks.py')
encoder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(encoder)


class CoverageTests(unittest.TestCase):
    def test_split_selection_file_boundary_and_default(self):
        # Real JSONL reads with absent, forbidden files: train-only must succeed
        # without opening either val or test; the default must require val.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            def write_split(split, count):
                rows = []
                for i in range(count):
                    text = f"sample {i}"
                    rows.append({'event_id': f'{split}_{i}', 'split': split,
                                 'model_text': text,
                                 'model_text_sha256': hashlib.sha256(text.encode()).hexdigest()})
                data = b''.join((json.dumps(row) + '\n').encode() for row in rows)
                (folder / (split + '.jsonl')).write_bytes(data)
                return hashlib.sha256(data).hexdigest()

            hashes = {'train': write_split('train', 173)}
            # Use the actual excluded IDs so the frozen 171-row assertion is exercised.
            train_path = folder / 'train.jsonl'
            records = [json.loads(line) for line in train_path.read_text().splitlines()]
            records[0]['event_id'], records[1]['event_id'] = sorted(encoder.EXCLUDE)
            data = b''.join((json.dumps(row) + '\n').encode() for row in records)
            train_path.write_bytes(data)
            hashes['train'] = hashlib.sha256(data).hexdigest()
            hashes['val'] = 'unused'
            common = ['--model-dir', tmp, '--text-dir', tmp, '--out', str(folder / 'out'),
                      '--model-revision', 'a' * 40, '--code-commit', 'b' * 40]
            with mock.patch.dict(encoder.EXPECTED, hashes):
                train_args = encoder.parse_args(common + ['--splits', 'train'])
                self.assertEqual(list(encoder.load_selected_rows(folder, train_args.splits)), ['train'])
                # Exercise main through the CUDA guard, before any model load.
                with mock.patch.object(encoder, 'load_rows', wraps=encoder.load_rows) as loader, \
                     mock.patch('torch.cuda.is_available', return_value=False):
                    with self.assertRaisesRegex(RuntimeError, 'one CUDA GPU'):
                        encoder.main(common + ['--splits', 'train'])
                    self.assertEqual([call.args[1] for call in loader.call_args_list], ['train'])
                default_args = encoder.parse_args(common)
                self.assertEqual(default_args.splits, ['train', 'val'])
                with self.assertRaises(FileNotFoundError):
                    encoder.load_selected_rows(folder, default_args.splits)
                hashes['val'] = write_split('val', 149)
                encoder.EXPECTED['val'] = hashes['val']
                self.assertEqual(list(encoder.load_selected_rows(folder, default_args.splits)), ['train', 'val'])
                with self.assertRaises(SystemExit):
                    encoder.parse_args(common + ['--splits', 'test'])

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
