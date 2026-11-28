#!/usr/bin/env python3
"""Describe source/model-text scope without modifying frozen text or embeddings."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
import sys
import unicodedata
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.encode_fed_qwen_chunks import load_rows, sha
from scripts.audit_fed_text_semantics import NUMBERS


def normalize(text):
    value = unicodedata.normalize('NFKC', text)
    value = re.sub(r'(?<=\w)-[ \t]*\n[ \t]*(?=\w)', '', value)
    lines = []
    for line in value.splitlines():
        # Do not drop bare numeric lines: they may be actual table cells.
        if re.fullmatch(r'\s*Page\s+\d+\s*', line, re.I) or re.fullmatch(r'[_\s]+', line):
            continue
        if line.strip() == 'Federal Open Market Committee':
            continue
        lines.append(line)
    value = ' '.join(lines)
    value = re.sub(r'(?<=\d)\s*\.\s*(?=\d)', '.', value)
    return re.sub(r'\s+', ' ', value).strip()


def numeric_counter(text):
    result = Counter()
    for match in NUMBERS.finditer(text):
        token = match.group().strip().lower()
        unit = 'pct' if re.search(r'percent|%', token) else ('bp' if 'basis point' in token else '')
        value = re.match(r'[+-]?\d+(?:[.,]\d+)*', token).group().replace(',', '')
        try:
            number = format(Decimal(value).normalize(), 'f')
        except InvalidOperation:
            number = 'nondecimal:' + value  # Dates/section numbers with several dots stay lexical.
        result[(number, unit)] += 1
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--text-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args();a.out.mkdir(parents=True, exist_ok=False)
    rows = load_rows(a.text_dir, 'train')
    documents, contexts = [], []
    for r in rows:
        original, model = r['text'], r['model_text']
        norm_source, norm_model = normalize(original), normalize(model)
        missing = numeric_counter(norm_source) - numeric_counter(norm_model)
        record = {'event_id': r['event_id'], 'type': r['event_type'], 'same_text': original == model,
            'source_chars': len(original), 'model_chars': len(model),
            'raw_source_numeric_spans': len(NUMBERS.findall(original)),
            'raw_model_numeric_spans': len(NUMBERS.findall(model)),
            'normalized_source_numeric_spans': sum(numeric_counter(norm_source).values()),
            'normalized_model_numeric_spans': sum(numeric_counter(norm_model).values()),
            'normalized_excess_source_numeric_occurrences': sum(missing.values()),
            'explicit_source_page_labels': len(re.findall(r'^\s*Page\s+\d+\s*$', original, re.I | re.M)),
            'source_bare_numeric_lines': len(re.findall(r'^\s*\d+\s*$', original, re.M)),
            'scope_phrases': {term: {'source': len(re.findall(re.escape(term), original, re.I)),
                                     'model': len(re.findall(re.escape(term), model, re.I))}
                             for term in ('summary of economic projections', 'economic projections', 'figure', 'median')}}
        documents.append(record)
        if r['event_id'] in ('min_20181219', 'min_20150917', 'min_20120620'):
            # Private examples only. These are scope samples, not policy-change labels.
            seen = Counter();sample = []
            model_counts = numeric_counter(norm_model)
            for match in NUMBERS.finditer(norm_source):
                key = next(iter(numeric_counter(match.group())))
                seen[key] += 1
                if seen[key] > model_counts[key] and len(sample) < 6:
                    sample.append(norm_source[max(0, match.start()-90):match.end()+90])
            contexts.append({'event_id': r['event_id'], 'source_kind': r['text_source'],
                'model_kind': r['model_text_source'], 'numeric_scope_samples': sample,
                'source_tail': norm_source[-600:], 'model_tail': norm_model[-600:]})
    grouped = {}
    for kind in sorted({r['type'] for r in documents}):
        selected = [r for r in documents if r['type'] == kind]
        grouped[kind] = {'documents': len(selected), 'same_text': sum(r['same_text'] for r in selected),
            **{key: sum(r[key] for r in selected) for key in ('source_chars', 'model_chars',
                'raw_source_numeric_spans', 'raw_model_numeric_spans', 'normalized_source_numeric_spans',
                'normalized_model_numeric_spans', 'normalized_excess_source_numeric_occurrences',
                'explicit_source_page_labels', 'source_bare_numeric_lines')}}
    aggregate = {'train_only': True, 'documents': len(rows), 'identical_text_documents': sum(r['same_text'] for r in documents),
        'source_sha256': sha(Path(__file__)), 'train_jsonl_sha256': sha(a.text_dir / 'train.jsonl'),
        'normalization': 'NFKC, join line-end word hyphenation, remove explicit Page N/footer/underscore lines, join decimal spacing, collapse whitespace; numeric value/percent units canonicalized. Bare numeric lines retained as possible table cells.',
        'by_type': grouped, 'scope_phrase_examples': [{k:r[k] for k in ('event_id', 'source_chars', 'model_chars', 'scope_phrases')}
            for r in documents if r['event_id'] in ('min_20181219', 'min_20150917', 'min_20120620')],
        'interpretation': 'PDF source and HTML model-text scope differ. Sampled minutes PDFs include economic-projection appendices/figures absent from model-text body. Page labels and formatting contribute but do not explain all differences. No frozen texts/embeddings changed. Appendix content may have been public before minutes release; availability/novelty not established by this audit.',
        'not_established': ['That excess source occurrences are new policy information omitted at decision time',
            'That numeric words in text are represented numerically by an embedding',
            'That total model-text token coverage implies full source-PDF content coverage']}
    for name,value in [('aggregate.json',aggregate),('private-documents.json',documents),('private-context-samples.json',contexts)]:
        (a.out/name).write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'documents':len(rows),'identical_text':aggregate['identical_text_documents'],
        'normalized_excess_numeric_occurrences':sum(r['normalized_excess_source_numeric_occurrences'] for r in documents)}))


if __name__ == '__main__':
    main()
