# Five-minute narration draft — Team 23

Narration: 530 words. Deadline: Friday, December 4, 2026, 6:00 p.m. Eastern. Maximum recording length: five minutes. Target 4:45 to preserve 15 seconds for transitions and delivery; 530 words is about 112 words per minute. Rehearse and trim if needed.

## Six-beat timing outline

| Time | Beat | Purpose |
| --- | --- | --- |
| 0:00–0:25 | Introduction and question | State title, team, authors, and why text may add information. |
| 0:25–1:00 | Reproduction and extensions | Explain the gate and team engineering and diagnostic work. |
| 1:00–1:35 | Evaluation repair | Explain duplicated price windows, screened C1, and remaining publication-time uncertainty. |
| 1:35–2:20 | R0–R3 controls | Compare correct/shuffled text and the zero-return baseline on the same C1 test. |
| 2:20–3:40 | Fed-focused architecture | Describe permitted price windows, events, forecast tokens, paragraph context and causal scale, with the zero-correction finding. |
| 3:40–4:45 | New-date check and conclusion | Explain the five-minute decision, non-transfer, uncertain text contrast, and bounded conclusion. |

## Narration

Hello, we are Team 23. Our project is “Learning When to Listen: Event-Aware Text Fusion for Financial Forecasting.” We ask whether economic announcement wording improves forecasts beyond recent S&P 500 prices. The opening slide lists our four members.

We began by reproducing GS-Fuse, prior work presented at KDD 2026. It combines price and text representations through a learned gate that controls how much the forecast listens to language. We explored mixture-of-experts routing and a Q-Former text reader, built cached representations, and checked the gate and training code. These extensions required systematic comparison, rather than assuming a more expressive fusion mechanism would improve prediction.

By the midterm, our audit found that 90.7 percent of our historical test events shared identical price windows with training events. This concerns our reproduction split, not every experiment in the original paper. We subsequently screened a chronological split with no audited price bars shared across splits. Retained article publication times remain uncertain, so we do not claim all information leakage was eliminated.

On this screened news task, controlled return experiments compared correct and substituted articles at the same checkpoint. Mean absolute error measures the average size of forecast errors; lower is better. One basis point is 0.01 percent. Averaged across four price channels and the 140-step path, R3 with correct versus substituted articles scored 80.615 and 80.618 basis points, while zero return scored 80.487. The paired interval crossed zero. This checkpoint showed no reliable advantage from the correct article. These long-horizon news scores are separate from the shorter Fed task that follows.

We then focused on official Federal Reserve releases. Suppose a statement arrives at 2:00. Assuming completed bars are available at their close, we decide at 2:05, after observing 35 completed five-minute price bars, and forecast six cumulative returns through the following half-hour. Our primary score averages errors at twenty and thirty minutes after that decision. The first five-minute reaction is already observed. Price training uses 205,201 overlapping windows from one index, while text supervision has 171 candidate training documents, 170 with eligible paragraphs. Windows are not independent announcements.

Our new design uses a 128-dimensional, four-block Transformer. One learned prediction token is copied six times, with different future time positions. Price-conditioned queries read current and previous announcement paragraphs. A scale computed only from recent prices handles changing volatility. Training and synthetic diagnostics show that the text path can learn; fitting error falls sharply, but later selection rejects its corrections. In this package, selected text and metadata paths therefore equal the local-price reference.

Finally, we froze the methods before scoring eight new 2026 dates. The local-price contrast against persistence changed from a positive development point estimate to a negative new-period estimate, with large uncertainty. A separate frozen text-plus-metadata model without price input had a favorable secondary contrast against metadata alone, but its interval crossed zero. Eight dates and uncertified historical text versions prevent strict confirmation.

We reproduced and extended the baseline, repaired an evaluation problem, and tested a more targeted design. We have not established reliable incremental text value. The next step is a larger independent event set with traceable release-time sources, followed by the frozen comparison.

## Source crosswalk

- Identity, original research question, reproduction and team roles: [whole-project history review](history-review.md), which cites the submitted midterm PDF and team workflow. The title and all four names are taken from the submitted PDF.
- Historical 90.7% price-window duplication and C1 audit: inventory; repository `analysis/text_value/c1_date_screen_v1_audit_summary.json`, `results/screened-price-only-v1/summary.md`. The screen removes cross-split shared price bars; text availability remains unverified.
- R0–R3 and the three R3 return errors: `results/adaeze-screened-r3-h200-v2/summary.md` and `docs/updates/2026-11-18-adaeze-r0-r2-results.md`. These are standardized as basis-point return MAE on screened C1, not comparable to the separate Fed cohort.
- Dense price/event counts, architecture and selected zero corrections: `experiments/volatility-semantic-innovation-v1/README.md`, `results/volatility-semantic-innovation-v1/summary.md`, and `results/event-distribution-full-refit-v1/summary.md`. Text is a residual component of a broader package; selection does not prove text has no information.
- Eight-date conditional forward result and five-minute cutoff: `results/fed-spx-conditional-forward-2026-v1/summary.md` and `experiments/fed-spx-conditional-forward-2026-v1/README.md`. Full-text-plus-metadata is a separate no-price Ridge reference, not pure text. Its exploratory interval crosses zero; current source bytes are not certified at release time.

No claims of novel state of the art, universal language uselessness, market efficiency, or completion of every planned task are intended.
