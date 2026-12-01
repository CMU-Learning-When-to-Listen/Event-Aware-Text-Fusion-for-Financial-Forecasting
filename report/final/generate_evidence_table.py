#!/usr/bin/env python3
"""Regenerate the compact evidence table from existing aggregate metrics only."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name('evidence-table.md')
def read(name):
    return json.loads((ROOT / 'results' / name / 'metrics.json').read_text())
lex = read('fed-lexical-reference-v1')
val = read('fed-price-text-references-v1')
pilot = read('fed-joint-reader-pilot-v1')
versions = read('fed-text-version-information-v1')
price = read('calendar-optimization-colab-v1')['development']
full_schedule = read('calendar-full-schedule-v1')
dec_reader = read('fed-dec-reader-train-v1')
def selected(name):
    alpha = lex['selected_alpha'][name]
    return next(x['pooled_mae_bp'] for x in lex['selection'][name] if x['alpha'] == alpha)
gain = val['paired_gain']['PriceMetadataDelta_vs_PriceMetadata']['10']
lines = [
    '# Evidence table — generated from saved aggregate metrics',
    '',
    'Run `python report/final/generate_evidence_table.py` from the repository root to regenerate. The rows answer different questions; do not rank scores across sections. Event MAE is release-instant-weighted over20/30 minutes; the dense price table is window-weighted over six5-minute horizons. All errors are in basis points, lower is better.',
    '',
    '## Dense price optimization - exposed development', '',
    '| Frozen forecast | Mean six-horizon MAE (bp) |', '|---|---:|',
    f"| Selected aligned-MAE Transformer | {price['winner_mae_bp']:.6f} |",
    f"| Fresh SmoothL1 Transformer | {price['reference_mae_bp']:.6f} |",
    f"| TrainMedian | {price['train_median_mae_bp']:.6f} |",
    f"| Persistence | {price['persistence_mae_bp']:.6f} |", '',
    'Seven candidates were chosen using a separate earlier selection fold. The small differences have no new paired uncertainty interval and are not independent confirmation. Source: [price metrics](../../results/calendar-optimization-colab-v1/metrics.json).', '',
    '## Original price schedule — fit and selection only', '',
    '| Checkpoint | Fit MAE (bp) | Selection MAE (bp) |', '|---|---:|---:|',
    f"| Selected epoch25 | {full_schedule['selection_best']['train_mae_bp']:.6f} | {full_schedule['selection_best']['select_mae_bp']:.6f} |",
    f"| Final epoch60 | {full_schedule['snapshots']['60']['train_mae_bp']:.6f} | {full_schedule['snapshots']['60']['select_mae_bp']:.6f} |", '',
    'Continued fitting does not improve the selected forecast. No2018–2019 score or independent outcomes were opened. This does not certify global convergence. Source: [full-schedule metrics](../../results/calendar-full-schedule-v1/metrics.json).', '',
    '## Matched DEC reader — original-training development', '',
    '| Selected head | Updates | Development MAE (bp) |', '|---|---:|---:|',
    *[f"| {name} | {dec_reader['selected_updates'][name]} | {dec_reader['selected_development_metrics'][name]['mean_mae_bp']:.6f} |" for name in ('PriceOnly', 'MLP-Metadata', 'MLP-Text', 'Attn-Metadata', 'Attn-Text')], '',
    'The57 development documents on55 dates also select stopping. Zero text/metadata gain follows from identical zero corrections, not zero uncertainty about language information. Source: [DEC reader metrics](../../results/fed-dec-reader-train-v1/metrics.json).', '',
    '## Original-training chronological folds — recipe selection',
    '',
    '| Fixed Ridge reference | Selected pooled MAE (bp) |', '|---|---:|',
    f"| Price + metadata | {selected('PriceMetadata'):.6f} |",
    f"| Price + metadata + TF-IDF | {selected('PriceMetadataTfidf'):.6f} |",
    '',
    'These scores include selection on the same folds and are not independent estimates. Source: [lexical metrics](../../results/fed-lexical-reference-v1/metrics.json).',
    '',
    '## Reused validation — exploratory', '',
    '| Reference on the same 149 documents | MAE (bp) |', '|---|---:|',
]
for label, key in [('Price + metadata', 'PriceMetadata'), ('Price + metadata + full text', 'PriceMetadataFull'), ('Price + metadata + past text change', 'PriceMetadataDelta')]:
    lines.append(f"| {label} | {val['validation'][key]['mean_mae_bp']:.6f} |")
lines += ['', f"Past-change gain over price + metadata: {gain['gain_bp']:.6f} bp; exploratory 10-date-block 95% interval [{gain['ci95_bp'][0]:.6f}, {gain['ci95_bp'][1]:.6f}]. Historical custom Qwen input policy; the interval does not establish an advantage. Source: [Fed reference metrics](../../results/fed-price-text-references-v1/metrics.json).", '',
          f"The separately trained joint-reader pilot selected zero updates in all {len(pilot['selected_updates'])} arms, so identical forecasts do not test a nonzero text contribution. Source: [pilot metrics](../../results/fed-joint-reader-pilot-v1/metrics.json).", '',
          '## Source version audit — metadata, not forecasting', '',
          f"Current official HTML: {versions['rows']} documents ({versions['statements']} statements, {versions['minutes']} minutes); {versions['pdf_comparisons']} partial PDF cross-format checks; {versions['verified_same_day_archive_captures']} of 31 sources has a verified same-day capture, 608 seconds after release, whose normalized paragraphs and numeric multiset match current text; {versions['verified_release_time_or_5min_versions']} release-time or five-minute versions verified. This is not byte equality; the other 30 sources have no verified capture in this audit. Source: [version metrics](../../results/fed-text-version-information-v1/metrics.json) and [audit](../../results/fed-text-version-information-v1/summary.md).", '',
          '## Independent confirmation — not performed', '',
          'No frozen eligible cohort or candidate and no confirmation score. The repeatedly used validation and exposed reserved Fed period cannot serve as an independent test. See [confirmation rules](../../docs/CONFIRMATION_EVALUATION_RULES.md).', '']
OUT.write_text('\n'.join(lines))
