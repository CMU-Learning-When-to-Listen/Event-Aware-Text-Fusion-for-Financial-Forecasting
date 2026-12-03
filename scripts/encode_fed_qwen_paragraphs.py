#!/usr/bin/env python3
"""Encode certified builder-normalized training paragraphs, never validation/test."""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np
from scripts.encode_fed_qwen_chunks import EXPECTED, chunks, last_token_pool, load_rows, sha
from scripts.qwen_input_policy import MODEL_DEFAULT, frame_sequences, validate_tokenizer_policy

ROOT = Path(__file__).resolve().parents[1]
MODEL_MANIFEST = ROOT / 'experiments/fed-qwen-model-default-v2/train-cache.json'
MAP_SHA = '53f082812e0bbb7446a1383aa677ffed6e6faa6861b0b47e69516097ce8e89d2'
UNKNOWN_ID = 'testimony_quarles20181114a'
CERTIFIED = {'normalized_source_paragraphs', 'normalized_web_paragraphs'}


def recover_paragraphs(row, record):
    text = row['model_text']
    digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
    if record['event_id'] != row['event_id'] or digest != row['model_text_sha256'] or digest != record['model_text_sha256']:
        raise ValueError('document identity or source text SHA mismatch')
    if record['boundary_class'] not in CERTIFIED:
        raise ValueError('unknown or uncertified paragraph boundaries')
    spans = record['paragraph_spans']
    if not isinstance(spans, list) or not spans or len(spans) != record['paragraph_count'] or record['model_text_chars'] != len(text):
        raise ValueError('invalid span count or text length')
    paragraphs = []
    for i, span in enumerate(spans):
        if not isinstance(span, list) or len(span) != 2 or any(type(x) is not int for x in span):
            raise ValueError('invalid paragraph span')
        start, end = span
        if start != (0 if i == 0 else spans[i-1][1] + 1) or end <= start or end > len(text):
            raise ValueError('paragraph offsets not contiguous with single LF separator')
        if i and text[start-1] != '\n':
            raise ValueError('missing paragraph separator')
        paragraphs.append(text[start:end])
    if spans[-1][1] != len(text) or '\n'.join(paragraphs) != text or record['reassembly_sha256'] != digest:
        raise ValueError('paragraph reconstruction mismatch')
    return paragraphs


def load_certified(text_dir, map_path, map_manifest):
    manifest = json.loads(map_manifest.read_text())
    if (sha(map_path) != MAP_SHA or manifest.get('map_sha256') != MAP_SHA
        or manifest.get('schema') != 'fed-train-source-paragraph-spans-v1'
        or manifest.get('train_text_sha256') != EXPECTED['train']
        or manifest.get('documents') != 171 or manifest.get('exact_reassembly_documents') != 170
        or manifest.get('unknown_documents') != 1):
        raise ValueError('paragraph map/manifest mismatch')
    rows = load_rows(text_dir, 'train')
    records = [json.loads(line) for line in map_path.read_text(encoding='utf-8').splitlines()]
    by_id = {r['event_id']: r for r in records}
    if len(records) != 171 or len(by_id) != 171 or set(by_id) != {r['event_id'] for r in rows}:
        raise ValueError('paragraph map IDs mismatch')
    unknown = [r['event_id'] for r in records if r['boundary_class'] not in CERTIFIED]
    if unknown != [UNKNOWN_ID] or by_id[UNKNOWN_ID]['boundary_class'] != 'pdf_lines_unknown' or by_id[UNKNOWN_ID]['paragraph_spans'] is not None:
        raise ValueError('unknown paragraph exclusion mismatch')
    selected = [(row, recover_paragraphs(row, by_id[row['event_id']])) for row in rows if row['event_id'] != UNKNOWN_ID]
    if len(selected) != 170 or sum(len(paras) for _, paras in selected) != 5359:
        raise ValueError('certified paragraph count mismatch')
    return selected


def segment(paragraph_tokens, chunk_size=1024, prefix_budget=2048):
    if chunk_size != 1024 or prefix_budget != 2048 or not paragraph_tokens:
        raise ValueError('unexpected token recipe')
    parts = []
    for tokens in paragraph_tokens:
        parts.extend(chunks(tokens, chunk_size))
    prefix = []
    remaining = prefix_budget
    for i, part in enumerate(parts):
        if remaining <= 0:
            break
        n = min(remaining, len(part))
        prefix.append((i, part[:n]))
        remaining -= n
    return parts, prefix


def pooled(vectors, weights):
    mean = np.average(np.asarray(vectors, dtype=np.float64), axis=0, weights=weights)
    norm = np.linalg.norm(mean)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError('nonfinite or zero pooled embedding')
    return (mean / norm).astype(np.float32)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model-dir','text-dir','paragraph-map','map-manifest','out'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--code-commit', required=True)
    parser.add_argument('--preflight', action='store_true', help='validate inputs and model files without GPU or output')
    a = parser.parse_args(argv)
    if not re.fullmatch(r'[0-9a-f]{40}', a.code_commit) or subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip() != a.code_commit:
        raise ValueError('source commit mismatch')
    if a.out.exists():
        raise FileExistsError('output must not already exist')
    selected = load_certified(a.text_dir,a.paragraph_map,a.map_manifest)
    model_manifest = json.loads(MODEL_MANIFEST.read_text())
    if model_manifest['train_jsonl_sha256'] != EXPECTED['train'] or model_manifest['revision'] != '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3':
        raise ValueError('model manifest mismatch')
    files = {f.relative_to(a.model_dir).as_posix(): sha(f) for f in sorted(a.model_dir.rglob('*')) if f.is_file()}
    if files != model_manifest['model_files_sha256']:
        raise ValueError('model snapshot hash mismatch')
    if a.preflight:
        print('Preflight passed: 170 certified original-training documents, 5359 paragraphs; GPU not used.')
        return
    import torch
    from transformers import AutoModel, AutoTokenizer
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('exactly one CUDA GPU required')
    tokenizer = AutoTokenizer.from_pretrained(a.model_dir, local_files_only=True, padding_side='left')
    model = AutoModel.from_pretrained(a.model_dir, local_files_only=True, torch_dtype=torch.bfloat16).cuda().eval()
    if model.config.model_type != 'qwen3' or model.config.hidden_size != 1024:
        raise ValueError('unexpected model architecture')
    terminal = validate_tokenizer_policy(tokenizer, MODEL_DEFAULT)
    sequences, offsets, prefix_refs, paragraph_counts, paragraph_offsets = [], [0], [], [], [0]
    for _, paragraphs in selected:
        tokens = [tokenizer(p, add_special_tokens=False, truncation=False)['input_ids'] for p in paragraphs]
        parts, prefix = segment(tokens)
        for paragraph in tokens:
            paragraph_offsets.append(paragraph_offsets[-1]+len(chunks(paragraph,1024)))
        start = len(sequences)
        sequences.extend(parts)
        offsets.append(len(sequences))
        prefix_refs.append([(start+i, part) for i, part in prefix])
        paragraph_counts.append(len(paragraphs))
    partials, prefix_indices = [], []
    for refs in prefix_refs:
        ids = []
        for index, part in refs:
            if len(part) == len(sequences[index]):
                ids.append(index)
            else:
                ids.append(len(sequences)+len(partials));partials.append(part)
        prefix_indices.append(ids)
    all_content = sequences + partials
    framed = frame_sequences(all_content, MODEL_DEFAULT, model.config.max_position_embeddings)
    a.out.mkdir(parents=True)
    encoded = []
    with torch.inference_mode():
        for start in range(0,len(framed),8):
            batch = tokenizer.pad({'input_ids':framed[start:start+8]},padding=True,return_tensors='pt')
            batch = {k:v.cuda() for k,v in batch.items()}
            hidden = model(**batch,use_cache=False).last_hidden_state
            vector = torch.nn.functional.normalize(last_token_pool(hidden,batch['attention_mask']).float(),p=2,dim=1)
            if not torch.isfinite(vector).all() or not torch.allclose(vector.norm(dim=1),torch.ones(len(vector),device=vector.device),atol=1e-5,rtol=1e-5):
                raise ValueError('chunk vector nonfinite or nonunit')
            encoded.append(vector.cpu().numpy())
    vectors = np.concatenate(encoded)
    counts = np.array([len(x) for x in sequences],dtype=np.int64)
    full = np.stack([pooled(vectors[a:b],counts[a:b]) for a,b in zip(offsets[:-1],offsets[1:])])
    prefix = np.stack([pooled(vectors[ids],[len(all_content[i]) for i in ids]) for ids in prefix_indices])
    if not all(np.isfinite(v).all() and np.allclose(np.linalg.norm(v,axis=1),1,atol=1e-5) for v in (full,prefix)):
        raise ValueError('document embedding nonfinite or nonunit')
    prefix_flat = [i for ids in prefix_indices for i in ids]
    prefix_offsets = np.cumsum([0]+[len(ids) for ids in prefix_indices],dtype=np.int64)
    output = a.out/'train.npz'
    np.savez_compressed(output,event_ids=np.asarray([row['event_id'] for row,_ in selected]),
        full_paragraph_embeddings=full,paragraph_prefix2048_embeddings=prefix,
        chunk_embeddings=vectors,doc_offsets=np.asarray(offsets,dtype=np.int64),
        chunk_content_token_counts=np.array([len(x) for x in all_content],dtype=np.int64),
        chunk_framed_token_counts=np.array([len(x) for x in framed],dtype=np.int64),
        prefix_chunk_indices=np.asarray(prefix_flat,dtype=np.int64),prefix_offsets=prefix_offsets,
        paragraph_counts=np.asarray(paragraph_counts,dtype=np.int64),
        paragraph_chunk_offsets=np.asarray(paragraph_offsets,dtype=np.int64),
        doc_content_token_counts=np.asarray([counts[a:b].sum() for a,b in zip(offsets[:-1],offsets[1:])],dtype=np.int64),
        prefix_content_token_counts=np.asarray([sum(len(all_content[i]) for i in ids) for ids in prefix_indices],dtype=np.int64))
    source_files = ('scripts/encode_fed_qwen_paragraphs.py','scripts/encode_fed_qwen_chunks.py','scripts/qwen_input_policy.py')
    report = {'scope':'original train only; 170 certified normalized-builder documents','excluded_unknown_id':UNKNOWN_ID,
        'map_sha256':MAP_SHA,'map_manifest_sha256':sha(a.map_manifest),'source_train_jsonl_sha256':EXPECTED['train'],
        'source_sha256':{name:sha(ROOT/name) for name in source_files},'code_commit':a.code_commit,
        'model_manifest_sha256':sha(MODEL_MANIFEST),'model_revision':model_manifest['revision'],'model_files_sha256':files,
        'dtype':'bfloat16','batch_size':8,'input_policy':MODEL_DEFAULT,'terminal_token_id':terminal,
        'pooling':'last nonpadding, float32 unit norm; content-token weighted mean then unit norm',
        'paragraphs':sum(paragraph_counts),'documents':len(selected),'full_chunks':len(sequences),'prefix_partial_chunks':len(partials),
        'content_tokens':int(counts.sum()),'framed_tokens_encoded':sum(map(len,framed)),
        'prefix_content_tokens':sum(len(all_content[i]) for i in prefix_flat),
        'prefix_framed_tokens':sum(len(framed[i]) for i in prefix_flat),
        'event_ids_sha256':hashlib.sha256('\n'.join(row['event_id'] for row,_ in selected).encode()).hexdigest(),
        'train_npz_sha256':sha(output),'torch':torch.__version__,'validation_or_test_opened':False,
        'limitations':'Builder-normalized paragraphs, not certified original PDF layout or publication-time bytes; complete model_text may omit PDF appendices.'}
    (a.out/'aggregate.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print('Encoded 170 certified training documents only.')

if __name__ == '__main__':
    main()
