#!/usr/bin/env python3
"""Read only exact train/val model_text; emit aggregate statistics, never raw text.
Character/whitespace-word statistics are NOT tokenizer counts. No test is opened.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import statistics

EXPECTED = {'train': '7d34c2a1f5a34ded2bc459cf1894f390048b2cb760479cd5475dc70aa7fc5760',
            'val': 'b2e52208741d3b1a4f32d55e5cd06292b275eaa92028b81b1d4aff8abd0495be'}
EXCLUDE = {'stmt_20081029a': 124, 'stmt_20140430a': 736}

def digest(data):
    return hashlib.sha256(data).hexdigest()

def summary(values):
    ordered = sorted(values)
    return {'count': len(values), 'min': min(values), 'median': statistics.median(values),
            'mean': statistics.mean(values), 'p90_nearest_rank': ordered[(9 * len(values) + 9)//10 - 1],
            'max': max(values)}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--text-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    report = {'schema_version': 1, 'cohort': 'FED-PXTX-ALL-REL5-v2', 'test_opened': False,
              'source_jsonl_sha256': EXPECTED,
              'definitions': {'characters': 'Python Unicode code points', 'words': 'whitespace-separated nonempty strings; not tokens',
                'paragraphs': 'nonempty blocks separated by one or more blank lines; stored model_text may flatten original document structure',
                'numeric_positions': 'regex digit runs; start offset / document character length, in ten equal bins',
                'tail': 'last 25% of character positions; summaries of word, paragraph-start, and digit-run shares',
                'duplicates': 'identical UTF-8 model_text SHA256; within each split and across retained splits'},
              'tokenizer': {'available_locally': False, 'token_counts': None,
                'limitation': 'No exact local Llama tokenizer artifact found; character/word counts must not be interpreted as tokens.'},
              'previous_encoder_cap': {'max_tokens': 2048, 'reached_cap': {'train': 62, 'val': 70},
                'interpretation': 'Recorded encoded lengths equal 2048. This does not establish that every such document was actually truncated.'},
              'exclusion_evidence': {'source': 'results/fed-spx-text-files-v2/README.md#known-issues',
                'reason': 'Minutes-statement extraction incomplete; documented 124/~1649 and 736/~5359 characters respectively.',
                'excluded_train_event_ids': sorted(EXCLUDE)}, 'splits': {}}
    all_hashes = {}
    for split in ('train', 'val'):
        data = (a.text_dir / (split + '.jsonl')).read_bytes()
        if digest(data) != EXPECTED[split]:
            raise ValueError('Unexpected source fingerprint: ' + split)
        rows = [json.loads(line) for line in data.splitlines()]
        assert len(rows) == {'train': 173, 'val': 149}[split]
        assert len({r['event_id'] for r in rows}) == len(rows)
        for r in rows:
            assert r['split'] == split
            assert digest(r['model_text'].encode()) == r['model_text_sha256']
        if split == 'train':
            report['exclusion_evidence']['observed_character_counts'] = {
                r['event_id']: len(r['model_text']) for r in rows if r['event_id'] in EXCLUDE}
        rows = [r for r in rows if r['event_id'] not in EXCLUDE]
        chars, words, paras, digit_count, positions, tail_words, tail_paras, tail_digits = ([] for _ in range(8))
        hashes = Counter()
        for r in rows:
            t = r['model_text']; n = len(t); assert n
            w = list(re.finditer(r'\S+', t))
            blocks = list(re.finditer(r'(?:\A|\n\s*\n)(\S[\s\S]*?)(?=\n\s*\n|\Z)', t))
            digits = list(re.finditer(r'\d+', t))
            chars.append(n); words.append(len(w)); paras.append(len(blocks)); digit_count.append(len(digits))
            positions.extend(min(9, m.start()*10//n) for m in digits)
            for matches, output in ((w, tail_words), (blocks, tail_paras), (digits, tail_digits)):
                output.append(sum(m.start() >= .75*n for m in matches)/len(matches) if matches else 0)
            h = r['model_text_sha256']; hashes[h] += 1
            all_hashes.setdefault(h, []).append(split)
        report['splits'][split] = {'source_rows': 173 if split == 'train' else 149, 'retained_rows': len(rows),
            'document_types': dict(sorted(Counter(r['event_type'] for r in rows).items())),
            'lengths_by_document_type': {kind: {'characters': summary([len(r['model_text']) for r in rows if r['event_type'] == kind]),
                'whitespace_words': summary([len(r['model_text'].split()) for r in rows if r['event_type'] == kind])}
                for kind in sorted({r['event_type'] for r in rows})},
            'characters': summary(chars), 'whitespace_words': summary(words), 'paragraphs': summary(paras),
            'digit_runs': summary(digit_count), 'numeric_position_deciles': [Counter(positions)[i] for i in range(10)],
            'tail_word_share': summary(tail_words), 'tail_paragraph_start_share': summary(tail_paras),
            'tail_digit_run_share': summary(tail_digits),
            'duplicate_fulltext_groups': sum(v > 1 for v in hashes.values()),
            'duplicate_fulltext_extra_rows': sum(v-1 for v in hashes.values())}
    report['cross_split_identical_fulltext_groups'] = sum(len(set(v)) > 1 for v in all_hashes.values())
    report['script_sha256'] = digest(Path(__file__).read_bytes())
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print('Verified train=171 val=149; aggregate report written; test unopened.')

if __name__ == '__main__':
    main()
