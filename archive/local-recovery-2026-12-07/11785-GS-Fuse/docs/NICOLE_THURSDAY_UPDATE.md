# Nicole's update for Thursday, November 5

**Shareable handoff:** [Draft PR #1](https://github.com/DaezeI/11785-GS-Fuse-Submission-Public/pull/1) now contains the code, measured results, and [focused meeting brief](https://github.com/DaezeI/11785-GS-Fuse-Submission-Public/blob/nicole/text-value-audit/analysis/text_value/MEETING_BRIEF.md). Use that brief for the current text-value contribution; the material below is the earlier local audit write-up.

**Main result:** I independently checked Adaeze's three proposed splits against the actual price bars. All three have zero shared input/forecast bars across their training, validation, and test groups under the two timestamp rules tested. C1 is the forward-in-time option. Actual report availability remains unverified.

## What I did

- Downloaded the shared 331,256-row SP500 file and pinned the November 1 GitHub upload.
- Found **162 repeated price rows**, representing two repeated sessions: November 7, 2011 and February 2, 2012. The file also jumps backward in time at those points. The duplicate prices match exactly; I produced a separate sorted, deduplicated file with **331,094 rows**.
- Checked full **35-bar input + 140-bar forecast** intervals for every listed event and every split pair, rather than checking event dates alone. Tested the old 08:30 rule and the proposed category-4-at-14:00 rule with strictly earlier input bars. All tested windows were complete.
- Recalculated the interpretation of Adaeze's uploaded text-control results.
- Trained/evaluated a small linear price-only reference on C1 using CPU, selecting its setting on validation only. Also evaluated repeat-last-price and always-up references.

## C1 split check

| Group | Events | Event dates |
|---|---:|---|
| Training | 6,167 | 2008-01-10 to 2017-10-04 |
| Validation | 2,500 | 2017-10-11 to 2021-01-05 |
| Test | 2,921 | 2021-01-12 to 2024-04-05 |

**Shared price bars across groups: 0.** This is a verified window-separation result, not proof that publication timestamps or all training stages are correct. C2/C3 are retrospective stress tests because some training dates follow test dates.

## What the existing text experiment means

| Input | Reported overall MSE | Reported H=140 direction accuracy |
|---|---:|---:|
| Real text | 0.000667007 | 49.94% |
| Shuffled text | 0.000667798 | 50.11% |
| No text | 0.000708664 | 51.14% |

- Scrambling text raises MSE only **0.12%**.
- Real text has **5.88% lower MSE** than no text.
- No text improves reported direction accuracy by **1.20 percentage points**.

**My interpretation:** this checkpoint changes little when the specific article is swapped. Yet removing text hurts price error, so the evidence does not establish that text is useless. It also does not identify the cause. The controls need checkpoint/split details and per-event outputs before we can assess uncertainty or gains by event type/volatility.

## New price-only reference

On the C1 test examples, the linear price model has H=140 MSE **0.010706**, versus **0.010464** for repeating the last price. Its endpoint direction accuracy is **52.21%**, versus **54.16%** for always predicting up. It does not beat those simple references at H=140. This is a newly run baseline, not DLinear or a reproduction of the old checkpoint. The old control scores use a different protocol/scale and should not be compared numerically with these scores.

## What remains before corrected model experiments

1. Confirm original report types, release times, price timezone, and whether bar labels mark start or end. A fixed time is insufficient for all historical FOMC statements: an official 2008 example was scheduled at 14:15, while the Fed documents different timing in 2011. This is a reason to verify source metadata, not a claim about an unidentified category's contents. [Federal Reserve 2008 minutes](https://www.federalreserve.gov/monetarypolicy/fomcminutes20080318.htm), [Federal Reserve timing discussion](https://www.federalreserve.gov/econres/notes/feds-notes/questions-and-answers-the-information-content-of-the-post-fomc-meeting-press-conference-20211012.html).
2. The [CMU team project document](https://docs.google.com/document/d/1FIIKD5c7RfsOzfk5lfy0GKHgZAddM-3slggN4DYq1j0/edit) explains that the 90.7% result uses 11,647 events filtered for clean market trading days, while 98.8% uses the raw folder list. This supplies a documented explanation for the different populations; the exact filtering implementation still needs independent reproduction. The audit lists **2,453** test events and the control note lists **2,329**.
3. Connect C1 to all training stages and evaluation. The notes reference a loading function absent from the uploaded module; the training entrypoint still uses the old loader. Confirm whether Adaeze has that integration locally.
4. Use checkpoints trained only on the agreed training data for final comparisons. Existing checkpoints can support diagnosis, but their split history needs verification.

## Request to the team

First finish inspecting the team's CMU Drive through the signed-in browser. Its contents are not all accessible through the current Drive connection. Ask the team only for items still missing after that inspection: the exact filtering/control scripts, checkpoint identity, split used, no-text definition, and saved per-event predictions. These predictions would support event-type, pre-event-volatility, and horizon analysis on CPU. A sampled in-range event folder still appeared empty in the CMU browser; this does not establish that the complete dataset is unavailable elsewhere.

## Reproduce / evidence

- `python3 scripts/audit_shared_splits.py`
- `python3 scripts/build_nicole_meeting_report.py`
- `python3 -m unittest discover -s tests -p 'test_shared_split_audit.py'`
- `python3 -m unittest discover -s tests -p 'test_text_prediction_analysis.py'`
- Numerical evidence: `analysis/nov03/results/audit_results.json` and `event_windows.csv`.
- Input price SHA256: `6a873b1d72d27f9188c6bf12acb756775916be8ed9ff42d9e9dd98028f68de2a`.
- Source commit: `02f2b742960384161a7ea0c79aacabb9eea43d9b`.

The text table is a reanalysis of uploaded aggregate results. The split/window audit and price references were independently executed. No new GS-Fuse text-control inference or corrected retraining has been performed.
