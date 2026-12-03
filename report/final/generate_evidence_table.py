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
corpus = json.loads((ROOT / 'results/fed-text-corpus-scope-v1/aggregates.json').read_text())['splits']['all']
price = read('calendar-optimization-colab-v1')['development']
full_schedule = read('calendar-full-schedule-v1')
dec_reader = read('fed-dec-reader-train-v1')
framing = read('fed-qwen-development-framing-v1')
truncation = json.loads((ROOT / 'results/fed-qwen-truncation-train-v1/aggregate/metrics.json').read_text())
fusion = json.loads((ROOT / 'results/event-distribution-fusion-v1/final-metrics.json').read_text())
full_refit = read('event-distribution-full-refit-v1')
paragraph = read('fed-qwen-paragraph-comparison-v1')
prefix_supplement = read('fed-qwen-paragraph-prefix-supplement-v1')
paragraph_reader = read('fed-paragraph-reader-train-v1')
content_controls = read('event-distribution-full-content-controls-v1')
no_price = read('fed-text-only-corrected-ridge-v1')
paragraph_event = read('event-distribution-paragraph-train-v1')
scale_probe = json.loads((ROOT / 'results/event-semantic-scale-preflight-v1/aggregate.json').read_text())
synthetic = json.loads((ROOT / 'results/event-semantic-trainability-v1/provenance.json').read_text())
policy_sensitivity = read('fed-text-semantic-counterfactual-v1')
volatility = read('volatility-semantic-innovation-v1')
vol_native = json.loads((ROOT / 'results/volatility-semantic-innovation-v1/native-aggregate.json').read_text())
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
          f"The separately trained joint-reader pilot selected zero updates in all {len(pilot['selected_updates'])} arms, so identical forecasts do not test a nonzero text contribution. Source: [pilot metrics](../../results/fed-joint-reader-pilot-v1/metrics.json).", '']
lines += ['', '## Corrected framing — reused development', '',
          '| Fixed reference on the same 149 documents | MAE (bp) |', '|---|---:|']
for label, key in [('Price + metadata', 'PriceMetadata'), ('Model-default text change', 'model-default-v2-Delta')]:
    lines.append(f"| {label} | {framing['metrics'][key]['mean_mae_bp']:.6f} |")
fg = framing['paired_gain']['model-default-v2-Delta_vs_PriceMetadata']
lines += ['', f"Gain versus PriceMetadata: {fg['10']['gain_bp']:.6f} bp; exploratory 5-date 95% interval [{fg['5']['ci95_bp'][0]:.6f}, {fg['5']['ci95_bp'][1]:.6f}] and 10-date interval [{fg['10']['ci95_bp'][0]:.6f}, {fg['10']['ci95_bp'][1]:.6f}]. Both cross zero. Source: [framing metrics](../../results/fed-qwen-development-framing-v1/metrics.json).", '',
          '## Corrected prefix/full — original-training folds', '',
          '| Fixed reference | Selected pooled MAE (bp) |', '|---|---:|']
for label, key in [('Price + metadata', 'PriceMetadata'), ('Corrected prefix 2,048', 'CorrectedPrefix2048'), ('Corrected full content', 'CorrectedFull')]:
    alpha = truncation['selected_alpha'][key]
    value = next(v['pooled_mae_bp'] for v in truncation['arms'][key] if v['alpha'] == alpha)
    lines.append(f'| {label} | {value:.6f} |')
lines += ['', 'These are selected and scored on the same training folds. Full versus prefix also changes chunking and pooling, so it is a package comparison. Source: [prefix/full metrics](../../results/fed-qwen-truncation-train-v1/aggregate/metrics.json).', '',
          '## Matched paragraph and single-pass prefix — 128 training-fold events', '',
          '| Fixed representation | Selected pooled MAE (bp) |', '|---|---:|']
for label, key in [('Price + metadata','PriceMetadata'),('Continuous full','ContinuousFull'),('Full paragraph','FullParagraph'),('Paragraph prefix 2048','ParagraphPrefix2048')]:
    selected_alpha = paragraph['selected_alpha'][key]
    lines.append(f"| {label} | {next(x['pooled_mae_bp'] for x in paragraph['arms'][key] if x['alpha']==selected_alpha):.6f} |")
supplement_value = next(x['pooled_mae_bp'] for x in prefix_supplement['alphas'] if x['alpha']==prefix_supplement['selected_alpha'])
lines += [f'| Single-pass First2048 (post-result supplement) | {supplement_value:.6f} |', '',
          'All 170 eligible documents share the same three original-fold intersections and 128 OOF events. The single-pass arm was specified after the other outcomes; coverage, tokenization and pooling differ. The same folds select and report alpha, with no independent conclusion. Sources: [four-arm metrics](../../results/fed-qwen-paragraph-comparison-v1/metrics.json), [supplement metrics](../../results/fed-qwen-paragraph-prefix-supplement-v1/metrics.json).', '',
          '## Literal-paragraph reader — 56 selection documents', '',
          '| Fixed reader | Selected updates | Selected MAE (bp) |', '|---|---:|---:|']
for name in ('PriceOnly','MLP-Metadata','MLP-Text','Attn-Metadata','Attn-Text'):
    arm=paragraph_reader['arms'][name]
    lines.append(f"| {name} | {arm['selected_updates']} | {arm['recomputed_dev_mae_bp_float64']:.6f} |")
lines += ['', 'Both text readers and matched metadata partners select zero; their identical predictions are algebraic, not zero uncertainty about text. These 56 original-training documents select the checkpoints. Source: [reader metrics](../../results/fed-paragraph-reader-train-v1/metrics.json).', '',
          '## Synthetic semantic trainability — fit only, no market labels', '',
          '| Condition | Best normalized synthetic MAE |', '|---|---:|']
for name in ('Metadata','TextNative','TextStd32'):
    lines.append(f"| {name} | {synthetic['conditions'][name]['best_normalized_mae']:.6f} |")
lines += ['', f"At initialization the semantic-to-structural token RMS ratio is {100*scale_probe['current']['scale']['1']['semantic_to_zero_token_rms_ratio']:.3f}% at scale 1 and {100*scale_probe['current']['scale']['32']['semantic_to_zero_token_rms_ratio']:.2f}% at scale 32. Both text scales fit the artificial signal; this unlabeled geometry and synthetic fit do not establish a cause of the market outcome. Sources: [scale preflight](../../results/event-semantic-scale-preflight-v1/aggregate.json), [synthetic provenance](../../results/event-semantic-trainability-v1/provenance.json).", '',
          '## Paragraph event-token arms — same 56 selection documents', '',
          '| Arm | Selected pass | Median MAE (bp) | Mean pinball (bp) |', '|---|---:|---:|---:|']
for name in ('Price','Metadata','TextNative','TextStd32'):
    value=paragraph_event['results'][name]['20_30'];selected_pass=0 if name=='Price' else paragraph_event['runs'][name]['selected_pass']
    lines.append(f"| {name} | {selected_pass} | {value['mae']:.6f} | {value['pinball_mean']:.6f} |")
pp=paragraph_event['paired']['TextStd32_vs_Metadata']['20_30']['mae']; pn=paragraph_event['paired']['TextNative_vs_Metadata']['20_30']['mae']
lines += ['', f"Primary TextStd32 gain over Metadata (Metadata MAE minus TextStd32 MAE): {pp['5']['gain_bp']:+.6f} bp; 5-date interval [{pp['5']['ci95_bp'][0]:.6f}, {pp['5']['ci95_bp'][1]:.6f}] and 10-date [{pp['10']['ci95_bp'][0]:.6f}, {pp['10']['ci95_bp'][1]:.6f}]. Native versus Metadata gain: {pn['5']['gain_bp']:+.6f} bp; 5-date interval [{pn['5']['ci95_bp'][0]:.6f}, {pn['5']['ci95_bp'][1]:.6f}], 10-date [{pn['10']['ci95_bp'][0]:.6f}, {pn['10']['ci95_bp'][1]:.6f}]. Intervals are exploratory and unadjusted; these same 56 documents selected each checkpoint. TextStd32 selects zero and equals Price by construction. Pinball is secondary and cannot replace the primary MAE outcome. Source: [paragraph event metrics](../../results/event-distribution-paragraph-train-v1/metrics.json).", '',
          '## Integrated event-token forecasting — reused development', '',
          '| Foundation | Event input | 20/30-minute MAE (bp) |', '|---|---|---:|']
for foundation in ('joint', 'detached'):
    for input_name in ('Price', 'Metadata', 'Text'):
        key = f'{foundation}-{input_name}'
        lines.append(f"| {foundation} | {input_name} | {fusion['metrics'][key]['primary_20_30_mae_bp']:.6f} |")
primary = fusion['paired_gain']['joint-Text_vs_joint-Metadata']
lines += ['', f"Primary joint Text versus Metadata gain: {primary['5']['gain_bp']:.6f} bp; exploratory 5-date 95% interval [{primary['5']['ci95_bp'][0]:.6f}, {primary['5']['ci95_bp'][1]:.6f}] and 10-date interval [{primary['10']['ci95_bp'][0]:.6f}, {primary['10']['ci95_bp'][1]:.6f}]. Four event modules were refit on 171 original-training documents using fixed early price foundations and scored on 149 previously exposed development documents. The all-price-training refit is reported separately below. The primary result does not establish a text advantage; intervals are percentile date-block bootstrap, 2,000 resamples, unadjusted for multiplicity. Different selected pass budgets and foundations limit component attribution. Source: [fusion metrics](../../results/event-distribution-fusion-v1/final-metrics.json) and [result](../../results/event-distribution-fusion-v1/summary.md).", '',
          'Joint Text nominal 80% interval coverage is descriptive; its six-horizon pinball loss is higher than joint Price. Neither coverage alone nor cross-foundation differences establish text or risk success.', '']
lines += [          '## Full-training event-token refit — repeated development', '',
          '| Foundation | Event input | 20/30-minute MAE (bp) |', '|---|---|---:|']
full_dev = full_refit['development']
for foundation in ('joint', 'detached'):
    for input_name in ('Price', 'Metadata', 'Text'):
        key = f'{foundation}-{input_name}'
        lines.append(f"| {foundation} | {input_name} | {full_dev['metrics'][key]['primary_20_30_mae_bp']:.6f} |")
full_primary = full_dev['paired_gain']['joint-Text_vs_joint-Metadata']
constants = full_refit['secondary_constant_baselines']['mae_20_30_bp']
lines += ['', f"Primary joint Text versus Metadata gain: {full_primary['5']['gain_bp']:+.6f} bp; exploratory 5-date 95% interval [{full_primary['5']['ci95_bp'][0]:.6f}, {full_primary['5']['ci95_bp'][1]:.6f}] and 10-date interval [{full_primary['10']['ci95_bp'][0]:.6f}, {full_primary['10']['ci95_bp'][1]:.6f}]. Both cross zero; joint Text has higher error than joint Price. The 149 documents are reused development, not independent confirmation. Source: [full-refit metrics](../../results/event-distribution-full-refit-v1/metrics.json) and [summary](../../results/event-distribution-full-refit-v1/summary.md).", '',
          f"Constant references: Persistence {constants['Persistence']:.6f} bp; full-price-training median {constants['FullPriceTrainMedian']:.6f} bp; event-training weighted median {constants['EventTrainWeightedMedian']:.6f} bp. Both price foundations' paired 5/10-date intervals against all three constants cross zero, so no reliable price advantage is established.", '',
          'The verified 205,201 full-training price windows include 70 outside the earlier 205,131-window purged-fold union (35 at each of the 2016 and 2018 internal boundaries). Fixed joint/detached foundation passes are 9/19; event passes are 20/20/30/40 on all 171 documents. Coverage, scaling and replay all change together versus the early-foundation package.', '',
          '## Full-refit semantic interventions — reused 149 development documents', '',
          '| Contrast | Matched documents | Real-text gain (bp) | 10-date 95% interval |', '|---|---:|---:|---|']
for label,key in [('Real versus semantic zero','semantic-zero'),('Real versus earlier donor','past-only-donor')]:
    entry=content_controls['contrasts'][key];interval=entry['date_block_10']
    lines.append(f"| {label} | {entry['documents']} | {interval['gain_bp']:+.6f} | [{interval['ci95_bp'][0]:.6f}, {interval['ci95_bp'][1]:.6f}] |")
lines += ['', 'These 149 outcomes were repeatedly exposed; the donor contrast uses only its 142 matched rows. Intervals are exploratory and unadjusted. Source: [intervention metrics](../../results/event-distribution-full-content-controls-v1/metrics.json).']
ps=policy_sensitivity['conditions']['text-native']
lines += ['', '## Policy-paragraph interventions — original-fit outputs only', '',
          '| Fixed TextNative intervention | Fit documents | Mean absolute 20/30 prediction change (bp) |', '|---|---:|---:|']
for label,key in [('Policy paragraph zero','policy_zero60'),('Policy zero, matched subset','policy_zero13'),('Matched paragraph zero','control_zero13'),('Swap policy and matched paragraph','swap13')]:
    entry=ps[key];lines.append(f"| {label} | {entry['count']} | {entry['mean_absolute_median_delta_bp']:.6f} |")
lines += ['', 'The 13 control paragraphs have cached original content-token counts within 10% of their corresponding policy paragraphs; they are not exact token-count matches. Zeroing and swapping are artificial slot interventions. Metadata and zero-head TextStd32 median and quantile outputs remain exactly invariant. This fit-only fixed-checkpoint sensitivity has no market-outcome scoring and is not accuracy, semantic correctness or a direction test; numeric and directional edits remain unexecuted and E05 remains partial. Source: [policy paragraph Phase A](../../results/fed-text-semantic-counterfactual-v1/metrics.json).', '']
np_metrics=no_price['metrics'];np_gain=no_price['text_plus_metadata_gain_vs_metadata']['date_block_10']
lines += ['', '## No-price text reference — reused 149 development documents', '', f"The separately trained no-price Metadata and Text+Metadata references score {np_metrics['MetadataAvailability']['mean_mae_bp']:.6f} and {np_metrics['FullText+MetadataAvailability']['mean_mae_bp']:.6f} bp; text gain {np_gain['gain_bp']:+.6f} bp with 10-date interval [{np_gain['ci95_bp'][0]:.6f}, {np_gain['ci95_bp'][1]:.6f}]. Text+Metadata is not pure text; linear and neural models do not isolate a price-backbone cause. These 149 outcomes were repeatedly exposed. Intervals are exploratory and unadjusted. Source: [no-price metrics](../../results/fed-text-only-corrected-ridge-v1/metrics.json).", '',
          '## Historical stored text scope', '',
          '| Audited cohort | Stored source = model | More than 2,048 tokens | Overlap with 31 recent candidates |', '|---|---:|---:|---:|',
          f"| {corpus['documents']} training/development documents | {corpus['byte_equal_source_model']} | {corpus['model_content_tokens_gt_2048']} | {corpus['recent_audit_type_date_joins']} |", '',
          'The historical evidence ledger contains tiers of different strength; the recent 31-candidate audit covers a separate population and cannot certify the historical rows. The audit does not newly certify first-publication times or exact bytes at the decision; D01 remains partial. Source: [corpus audit](../../results/fed-text-corpus-scope-v1/summary.md) and [aggregates](../../results/fed-text-corpus-scope-v1/aggregates.json).', '',
          '## Source version audit — metadata, not forecasting', '',
          f"Current official HTML: {versions['rows']} documents ({versions['statements']} statements, {versions['minutes']} minutes); {versions['pdf_comparisons']} partial PDF cross-format checks; {versions['verified_same_day_archive_captures']} of 31 sources has a verified same-day capture, 608 seconds after release, whose normalized paragraphs and numeric multiset match current text; {versions['verified_release_time_or_5min_versions']} release-time or five-minute versions verified. This is not byte equality; the other 30 sources have no verified capture in this audit. Source: [version metrics](../../results/fed-text-version-information-v1/metrics.json) and [audit](../../results/fed-text-version-information-v1/summary.md).", '',
          '## Independent confirmation — not performed', '',
          'No frozen eligible cohort or candidate and no confirmation score. The repeatedly used validation and exposed reserved Fed period cannot serve as an independent test. See [confirmation rules](../../docs/CONFIRMATION_EVALUATION_RULES.md).', '']
lines += ['', '## Volatility-aware semantic innovation — same 142 exposed development documents', '', '| Frozen forecast | 20/30-minute MAE (bp) |', '|---|---:|']
for name in ('Persistence', 'GlobalPrice', 'LocalPrice', 'Metadata', 'Text'):
    lines.append(f"| {name} | {volatility['metrics'][name]['mae_20_30_bp']:.6f} |")
vg=volatility['paired_gain']['LocalPrice_vs_Persistence']
lines += ['', f"Local price minus Persistence improvement: {vg['5']['gain_bp']:+.6f}bp; 5-date interval {vg['5']['ci95_bp']}; 10-date interval {vg['10']['ci95_bp']}. Both include zero. Metadata and Text select zero passes and equal Local exactly; this is not evidence of precise zero information in all text.", '', '| Native event head | Passes / updates | Selected pass | Initial fit MAE | Final fit MAE | Final selection MAE |', '|---|---:|---:|---:|---:|---:|']
for name in ('metadata','text'):
    e=vol_native['event'][name]
    lines.append(f"| {name} | {e['epochs']} / {e['updates']} | {e['selected_epoch']} | {e['fit_at_zero_bp']:.6f} | {e['fit_at_200_bp']:.6f} | {e['dev_at_200_bp']:.6f} |")
lines += ['', 'This package completed native training and fixed-exposure all-training refits. Local interval scores improve over Global but not over the initial local-scale interval; no learned risk improvement is established. Source: [development metrics](../../results/volatility-semantic-innovation-v1/metrics.json) and [native trajectories](../../results/volatility-semantic-innovation-v1/native-aggregate.json).', '']
sep = read('fed-sep-text-restoration-v1')
sc = [x for x in sep['native_curve'] if x.get('fit') and x.get('dev')]
lines += ['', '## Restored SEP text — fixed architecture and unchanged price inputs', '',
          f"Sixteen training and four later-development documents receive appended SEP text. Native fitting MAE falls from {sc[0]['fit']['mae_20_30_bp']:.6f} to {sc[-1]['fit']['mae_20_30_bp']:.6f}bp over200 passes; selection MAE rises from {sc[0]['dev']['mae_20_30_bp']:.6f} to {sc[-1]['dev']['mae_20_30_bp']:.6f}bp. Selected pass: {sep['native_selected_epoch']}.", '',
          f"On the same {sep['later_documents']} repeatedly exposed development documents, restored Text, body-only Text, and Metadata each score {sep['later_metrics']['Text']['mae_20_30_bp']:.6f}bp. Their forecasts are exactly equal because zero correction was selected. The source repair did not produce a selected improvement; this is neither an independent test nor proof that all policy language is uninformative. Source: [restoration metrics](../../results/fed-sep-text-restoration-v1/metrics.json).", '']
OUT.write_text('\n'.join(lines))

# Frozen external-period aggregate: separate from every development section above.
fwd=read('fed-spx-conditional-forward-2026-v1')
with OUT.open('a') as f:
    f.write('\n## Eight new2026 dates — conditional, not certified confirmation\n\n| Frozen path |20/30-minute MAE(bp)|\n|---|---:|\n')
    for name in ('Persistence','GlobalPrice','LocalPrice','Metadata','Text','NoPriceMetadata','TextOnly'):
        f.write(f"|{name}|{fwd['metrics'][name]['mae_20_30_bp']:.6f}|\n")
    f.write('\nNo fitting or selection on these eight dates. Current text/version and data-arrival assumptions remain conditional; ten-date block is ineligible. Local-price improvement does not transfer. Secondary no-price text contrast is positive but unresolved. [Source](../../results/fed-spx-conditional-forward-2026-v1/summary.md).\n')
