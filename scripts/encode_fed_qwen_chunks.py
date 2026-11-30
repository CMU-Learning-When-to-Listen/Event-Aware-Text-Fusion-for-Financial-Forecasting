#!/usr/bin/env python3
"""Offline Qwen3-Embedding encoding of continuous token chunks, never test data."""
import argparse
import hashlib
import json
import re
from pathlib import Path

if __package__:
    from .qwen_input_policy import POLICIES, RAW, frame_sequences, validate_tokenizer_policy
else:
    from qwen_input_policy import POLICIES, RAW, frame_sequences, validate_tokenizer_policy

EXPECTED = {'train': '7d34c2a1f5a34ded2bc459cf1894f390048b2cb760479cd5475dc70aa7fc5760',
            'val': 'b2e52208741d3b1a4f32d55e5cd06292b275eaa92028b81b1d4aff8abd0495be'}
EXCLUDE = {'stmt_20081029a', 'stmt_20140430a'}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def chunks(tokens, size):
    if size <= 0 or not tokens:
        raise ValueError('Positive chunk size and nonempty document required')
    return [tokens[start:start + size] for start in range(0, len(tokens), size)]


def last_token_pool(hidden, mask):
    """Select last nonpadding position, including left-padded batches."""
    import torch
    positions = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    last = positions.masked_fill(mask == 0, -1).max(dim=1).values
    if (last < 0).any():
        raise ValueError('Empty attention mask')
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), last]


def load_rows(folder, split):
    path = folder / (split + '.jsonl')
    if sha(path) != EXPECTED[split]:
        raise ValueError('Source JSONL SHA mismatch: ' + split)
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    assert len(rows) == {'train': 173, 'val': 149}[split]
    assert len({r['event_id'] for r in rows}) == len(rows)
    for r in rows:
        assert r['split'] == split
        assert hashlib.sha256(r['model_text'].encode()).hexdigest() == r['model_text_sha256']
    rows = [r for r in rows if r['event_id'] not in EXCLUDE]
    assert len(rows) == {'train': 171, 'val': 149}[split]
    return rows


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('model-dir', 'text-dir', 'out'):
        p.add_argument('--' + name, required=True, type=Path)
    p.add_argument('--model-revision', required=True)
    p.add_argument('--code-commit', required=True)
    p.add_argument('--chunk-tokens', type=int, default=1024)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--input-policy', choices=POLICIES, default=RAW,
                   help='raw-content-v1 preserves historical inputs; explicitly choose model-default-v2 for tokenizer framing')
    p.add_argument('--splits', nargs='+', choices=('train', 'val'), default=['train', 'val'],
                   help='Splits to encode; defaults to train and val. Test is never allowed.')
    a = p.parse_args(argv)
    if len(set(a.splits)) != len(a.splits):
        p.error('Each split may be selected only once')
    return a


def load_selected_rows(folder, splits):
    return {split: load_rows(folder, split) for split in splits}


def main(argv=None):
    a = parse_args(argv)
    if not re.fullmatch(r'[0-9a-f]{40}', a.model_revision):
        raise ValueError('Use an exact 40-character model revision SHA')
    if a.out.exists():
        raise FileExistsError('Output must not already exist')
    if a.chunk_tokens <= 0 or a.batch_size <= 0:
        raise ValueError('Chunk and batch sizes must be positive')
    if not a.model_dir.is_dir():
        raise ValueError('Model directory must exist locally')
    # Validate only selected splits before loading weights; never enumerate/open test.
    rows = load_selected_rows(a.text_dir, a.splits)
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Expose exactly one CUDA GPU')
    tokenizer = AutoTokenizer.from_pretrained(a.model_dir, local_files_only=True, padding_side='left')
    model = AutoModel.from_pretrained(a.model_dir, local_files_only=True, torch_dtype=torch.bfloat16).cuda().eval()
    if model.config.model_type != 'qwen3' or model.config.hidden_size != 1024:
        raise ValueError('Expected Qwen3-Embedding-0.6B with hidden dimension 1024')
    terminal_id = validate_tokenizer_policy(tokenizer, a.input_policy)
    framing_tokens = int(terminal_id is not None)
    if max(a.chunk_tokens, 2048) + framing_tokens > model.config.max_position_embeddings:
        raise ValueError('Requested token length exceeds model context')
    model_files = {f.relative_to(a.model_dir).as_posix(): sha(f)
                   for f in sorted(a.model_dir.rglob('*')) if f.is_file()}
    a.out.mkdir(parents=True)
    report = {'model_id': 'Qwen/Qwen3-Embedding-0.6B', 'model_revision': a.model_revision,
              'code_commit': a.code_commit, 'script_sha256': sha(Path(__file__)),
              'revision_provenance': 'Caller-supplied fixed local revision; file hashes identify actual local artifacts. No remote revision lookup performed.',
              'model_source_file_sha256': model_files, 'source_jsonl_sha256': {s: EXPECTED[s] for s in a.splits},
              'chunk_tokens': a.chunk_tokens, 'batch_size': a.batch_size, 'dtype': 'bfloat16',
              'input_policy': a.input_policy, 'terminal_token_id': terminal_id,
              'input_policy_helper_sha256': sha(Path(__file__).with_name('qwen_input_policy.py')),
              'pooling': 'last nonpadding hidden state then float32 L2 normalization',
              'segmentation': 'continuous nonoverlapping content IDs; not original paragraphs; framing follows input_policy',
              'first2048_comparison': 'First 2048 Qwen tokenizer IDs, not necessarily the same content as first 2048 Llama tokenizer IDs.',
              'test_opened': False, 'torch': torch.__version__, 'splits': {}, 'private_file_sha256': {}}

    def encode(sequences):
        outputs = []
        with torch.inference_mode():
            for start in range(0, len(sequences), a.batch_size):
                batch = tokenizer.pad({'input_ids': sequences[start:start+a.batch_size]},
                                      padding=True, return_tensors='pt')
                batch = {k: v.cuda() for k, v in batch.items()}
                hidden = model(**batch, use_cache=False).last_hidden_state
                vectors = torch.nn.functional.normalize(last_token_pool(hidden, batch['attention_mask']).float(), p=2, dim=1)
                if not torch.isfinite(vectors).all():
                    raise ValueError('Nonfinite embedding')
                outputs.append(vectors.cpu().numpy())
        return np.concatenate(outputs)

    for split in a.splits:
        token_lists = [tokenizer(r['model_text'], add_special_tokens=False, truncation=False)['input_ids'] for r in rows[split]]
        sequences, offsets, counts = [], [0], []
        for tokens in token_lists:
            parts = chunks(tokens, a.chunk_tokens)
            assert [t for part in parts for t in part] == tokens
            sequences.extend(parts)
            counts.extend(map(len, parts))
            offsets.append(len(sequences))
        lengths = np.asarray(list(map(len, token_lists)), dtype=np.int64)
        assert sum(counts) == int(lengths.sum())
        chunk_inputs = frame_sequences(sequences, a.input_policy, model.config.max_position_embeddings)
        first_content = [tokens[:2048] for tokens in token_lists]
        first_inputs = frame_sequences(first_content, a.input_policy, model.config.max_position_embeddings)
        chunk_vectors = encode(chunk_inputs)
        first_vectors = encode(first_inputs)
        assert chunk_vectors.shape == (len(sequences), 1024)
        assert first_vectors.shape == (len(rows[split]), 1024)
        target = a.out / (split + '.npz')
        np.savez_compressed(target, chunk_embeddings=chunk_vectors, doc_offsets=np.asarray(offsets, dtype=np.int64),
                            chunk_token_counts=np.asarray(counts, dtype=np.int64),
                            chunk_model_input_token_counts=np.asarray(list(map(len, chunk_inputs)), dtype=np.int64),
                            event_ids=np.asarray([r['event_id'] for r in rows[split]]),
                            doc_token_counts=lengths, first2048_embeddings=first_vectors,
                            first2048_token_counts=np.minimum(lengths, 2048),
                            first2048_model_input_token_counts=np.asarray(list(map(len, first_inputs)), dtype=np.int64))
        report['private_file_sha256'][target.name] = sha(target)
        report['splits'][split] = {'docs': len(rows[split]), 'full_tokens': int(lengths.sum()),
            'max_tokens': int(lengths.max()), 'token_percentiles': {str(q): float(np.percentile(lengths, q)) for q in (0,25,50,75,90,95,100)},
            'chunks': len(sequences), 'chunks_per_doc_percentiles': {str(q): float(np.percentile(np.diff(offsets), q)) for q in (0,50,90,100)},
            'chunk_tokens_sum': sum(counts),
            'chunk_model_input_tokens_sum': sum(map(len, chunk_inputs)),
            'first2048_model_input_tokens_sum': sum(map(len, first_inputs)),
            'tokens_lost': 0, 'nonfinite_values': 0}
    (a.out / 'aggregate.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print('Encoded ' + '/'.join(a.splits) + ' only; aggregate.json and private NPZ files saved.')


if __name__ == '__main__':
    main()
