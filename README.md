# Learning When to Listen: Event-Aware Text Fusion for Financial Forecasting

Code and results for our CMU 11-785 (Fall 2026) final project.

**Project page:** <https://cmu-learning-when-to-listen.github.io/Event-Aware-Text-Fusion-for-Financial-Forecasting/>
(a plain-language summary of the results and an interactive view of the ten model designs).

**Authors:** Yuening Lyu (Nicole), Adaeze Ilodianya, Ziyun Chen (Jessica), Zhaohan Liu (Joye)

We ask whether reading a Federal Reserve announcement improves an S&P 500
forecast once the first five minutes of the market's reaction are available.
We audited the published GS-Fuse benchmark, built a separate Fed benchmark around
official release times, and compared several ways of combining text with prices.
In these tests, text did not reliably lower forecast error.

This branch keeps only what the paper uses. The full research history (notes,
superseded runs, planning records) is preserved at the tag
[`research-archive-2026-12`](../../tree/research-archive-2026-12).

## Setup

```bash
conda env create -f environment.yml   # Python 3.11.9, PyTorch 2.3.0, transformers 4.43.1
conda activate gs-fuse
python scripts/check_text_value.py    # 25 CPU checks; tensor checks are skipped without PyTorch
python -m pytest tests                # focused unit tests (some need GPU packages)
```

`moment.yml` and `phi.yml` define the separate environments for the MOMENT and
Phi backbones used by the original GS-Fuse code. Training runs used one A100 or
H200 GPU; `scripts/delta/` holds the Slurm wrappers we used.

## Data

Raw market data, article text, embeddings, checkpoints and predictions are not
in Git. What each part of the paper needs:

| Data | Where it comes from | How it is built here |
|---|---|---|
| GS-Fuse benchmark (S&P 500 5-minute bars 2008–2024, 11,647 event articles) | The GS-Fuse release ([Zhang et al., KDD 2026](https://arxiv.org/abs/2605.28520)). Place `SP500.csv` in `data/series/` and the event folders in `data/event/`. | `data/dataloader.py` |
| C1 split (chronological, purged) and screened C1 split | Built from the benchmark | `splits/manifests/purged_split_c1_date_screen_v1.json` (6,167 / 2,302 / 2,236); audit in `analysis/text_value/` (`ARTICLE_DATE_AUDIT.md`, `c1_date_screen_v1_audit_summary.json`); builder `scripts/build_c1_date_screen.py` |
| Fed releases and release times | [federalreserve.gov](https://www.federalreserve.gov) | `scripts/build_fed_announcements_v2.py` → `analysis/macro_releases/fed_announcements_v2.csv` |
| Fed release ↔ price windows | Same `SP500.csv` | `scripts/build_fed_price_alignment.py` → `analysis/macro_releases/price_alignment_v1/` (time rules in `docs/updates/2026-11-22-fed-price-alignment.md`); loader `data/fed_price_dataset.py` |
| Fed text and embeddings | Fed archive text; Qwen3-Embedding-0.6B and Llama-3.1-8B from Hugging Face | `scripts/build_fed_spx_text_files.py`, `scripts/download_pinned_qwen.py`, `scripts/encode_fed_qwen_paragraphs.py`; input rules in `docs/FED_QWEN_INPUT_POLICY.md` |
| Eight 2026 release dates | [spx-0dte-archive](https://github.com/Alexduanran/spx-0dte-archive), commit `3216f0b` | `experiments/fed-spx-conditional-forward-2026-v1/cohort.json` |
| CAMEF event summaries | The CAMEF dataset (Zhang et al., 2025) | `scripts/build_direction_ft_targets.py` |

## Where each result in the paper comes from

Each result folder has a `summary.md` with the numbers, and usually a
`metrics.json` and `provenance.json` (code commit, input hashes, run IDs).
Exact arguments for each run are in the experiment's `README.md` or the
folder's summary.

| Paper | Result | Code | Evidence |
|---|---|---|---|
| Fig. 1, Table 2 rows 1–3 | GS-Fuse architecture, padding-mask fix, final-stage weight updates, MoE routing | `model/gs_fuse.py`, `train.py`, `interpret.py`, `scripts/run_variants.sh` | `analysis/qformer_padding/`, `results/jessica-r3-qformer-unfreeze-smoke-v1/`, `figures/interpretability/` |
| Sec. 3 audit, Table 3 | Shared price windows and article dates in the published split | `scripts/audit_shared_splits.py`, `scripts/audit_article_datelines.py`, `scripts/build_c1_date_screen.py` | `splits/DATA_SPLIT_LOGIC.md`, `analysis/text_value/` |
| Sec. 3, original split | Matched vs. shuffled vs. no-text articles (5.88%, 98.1%) | `scripts/run_text_controls.py`, `scripts/summarize_text_controls.py` | `task2_shuffled_text/`, `analysis/text_value/` |
| Table 1 | Published GS-Fuse vs. our runs; screened C1 article controls and last-value forecast | `train.py`, `scripts/run_text_controls.py`, `results/analyze_price_persistence.py`; recipe in `scripts/research_cycle/` | `results/screened-price-v1/`, `results/screened-price-seed1-v1/` |
| Table 2 rows 4–8 | Return loss R0–R3 and the compact CNN | `train.py`, `scripts/delta/adaeze_c1_return_*.sbatch` (see `docs/ADAEZE_R0_R3_DELTA_RUNBOOK.md`), `scripts/improvement/` | `results/screened-return-r0-r2-v1/`, `results/adaeze-screened-r3-h200-v2/`, `results/compact-direction-v1/`, `experiments/improvement-v1/` |
| Sec. 3, earlier-article control | Ridge with an earlier same-type article | `results/c1-article-readout-v1/article_readout.py` | `results/c1-article-readout-v1/` |
| Sec. 4 | First Fed version; expanded price training (978 → 205,201 windows) | `scripts/run_fed_price_baselines.py`, `scripts/diagnose_fed_training.py` | `results/fed-spx-price-baselines-v1/`, `results/fed-training-diagnostics-v1/` |
| Table 4, Treasury pilot (Sec. 5.1) | Pooled text vs. cross-attention, with and without a gate | `scripts/improvement/run_compact_treasury_crossattention.py` | `results/compact-treasury-crossattention-v1/` |
| Table 4, late fusion (Sec. 5.2) | Llama-3.1-8B text adjustment after the price CNN | `scripts/run_fed_spx_text.py` | `results/fed-spx-text-llama31-8b-v1/`, `experiments/fed-spx-text-llama31-8b-v1/` |
| Sec. 5.2, other text models | Ridge on prices, metadata and Qwen vectors; five trained readers | `scripts/run_fed_price_text_references.py`, `scripts/run_fed_joint_reader_pilot.py` | `results/fed-price-text-references-v1/`, `results/fed-joint-reader-pilot-v1/` |
| Table 4, early fusion (Sec. 5.2) | Joint and detached price model with metadata and text | `scripts/run_event_distribution_full_refit.py`, `scripts/score_event_distribution_full_refit.py` | `results/event-distribution-full-refit-v1/` |
| Tables 4–6, Algorithm 1 (Sec. 5.3) | Staged model: Local/Global price, metadata and text stages | `scripts/run_volatility_price.py`, `scripts/run_semantic_innovation.py`, `scripts/run_semantic_innovation_full.py`, `scripts/score_volatility_semantics.py`; selection rules in `docs/FINAL_MODEL_SELECTION_CONTRACT.md` | `results/volatility-semantic-innovation-v1/` |
| Sec. 5.3, restoring missing text | Restored economic projections in FOMC minutes | `scripts/run_sep_text_restoration.py`, `scripts/score_sep_text_restoration.py` | `results/fed-sep-text-restoration-v1/` |
| Table 7, Sec. 6 | Eight 2026 release dates, models fixed in advance | `scripts/conditional_spx_forward.py`, `scripts/run_fed_forward_text_reference.py` | `results/fed-spx-conditional-forward-2026-v1/`, `experiments/fed-spx-conditional-forward-2026-v1/` |
| Fig. 4 | Paired event-level intervals | `scripts/score_fed_spx_paired.py` | the result folders above; `results/fed-spx-paired-scorer-v1/` |
| Sec. 7, CAMEF study | RoBERTa-large direction fine-tuning with matched controls | `scripts/build_direction_ft_targets.py`, `scripts/finetune_camef_direction.py`, `scripts/run_direction_ft_queue.py`, `scripts/eval_direction_ft.py`, `scripts/eval_direction_ft_confirm.py` | `results/camef-direction-ft-v1/`, `results/camef-direction-ft-confirm-v1/`, pre-registrations in `docs/experiments/` |
| AI-use disclosure | Qwen end-of-text marker fix | `scripts/qwen_input_policy.py` | `docs/FED_QWEN_INPUT_POLICY.md`, `experiments/fed-qwen-model-default-v2/` |

Model, cohort and comparison IDs used in the summaries are defined in
`docs/NAMING.md`. Some summaries link to planning documents that now live only
in the archive tag.

## Repository layout

```
model/        GS-Fuse and its Q-Former / MoE variants
data/         loaders for the GS-Fuse benchmark, C1 splits and Fed price windows
splits/       split manifests and the leakage audit
scripts/      data builders, training, scoring and Slurm wrappers
experiments/  frozen configurations and cohorts for each run
results/      summaries, metrics and figures for each result in the paper
analysis/     C1 date audit, original-split text controls, Fed release tables
tests/        unit tests
```
