"""Create the accessible English companion to the full Chinese discussion brief."""
from brief_layout import *
from brief_additions import contribution_case,project_links

language('en')
d.core_properties.title='GS-Fuse Presentation Discussion Guide — English'
p('GS-Fuse Presentation Guide','Title')
p('Learning When to Listen: Event-Aware Text Fusion for Financial Forecasting','Subtitle')
p('CMU 11-785, Team 23\nYuening Lyu (Nicole), Adaeze Ilodianya (Adaeze)\nZiyun Chen (Jessica), Zhaohan Liu (Joye)\nEvidence reviewed through December 2, 2026')
h('The story we recommend telling')
p('Can an economic announcement tell us something about future market movements that recent prices have not already revealed? We began by reproducing a published price-and-text model. We then found an evaluation problem, rebuilt the comparisons and tested a more targeted forecasting design.')
p('Our strongest contribution is a reproducible investigation of what a text-fusion result actually establishes. The tested designs have not established reliable additional forecasting value from text. We can explain what was built, what the evidence rules out within its scope, and what remains unresolved.')
sub('How to use this guide')
table(['Part','Read this to…'],[
 ('A — Research story and contributions','Understand the project’s development and Nicole’s contribution case. Start here for the team meeting.'),
 ('B — Methods and evidence','Learn the unfamiliar terms, follow one concrete prediction example and interpret the results.'),
 ('C — Five-minute presentation','Plan the recording and use the English narration. The spoken script is separate from the explanatory notes.'),
 ('D — Reference material and links','Look up the 33 tasks, report requirements, technical details, project links and Drive folder roles.')
],[1.9,4.6])
explain('For a first-time reader:', 'Read A and the beginning of B before the script. For slide production, use the storyboard and three figure files; technical details are in D.')
explain('Status:', '30 tasks have bounded acceptance, F01/F02 remain partial strict-confirmation tasks, and F03 is conditionally inapplicable. This is not 33/33 and is not a percentage of research success.')
explain('Deadline:', 'Friday, December 4, 2026, 6:00 p.m. Eastern. Maximum video length: five minutes. We suggest rehearsing toward 4:45.')
p('This is a meeting and presentation guide, not the final 8–10-page course report or a submitted recording. The author order follows the team’s December 2 agreement.')

page();part('A  RESEARCH STORY AND CONTRIBUTIONS');h('From a promising idea to a testable research question')
sub('The starting idea')
p('A market price summarizes trading, but an announcement also explains policy and economic conditions. GS-Fuse, the prior work we reproduced, combines price and language representations through a learned gate. Think of the gate as a control over how much each source influences the forecast. A representation is a numerical description produced by a neural network.')
external('GS-Fuse prior work','https://arxiv.org/html/2605.28520v1')
sub('Why the project needed more than another fusion component')
p('A slightly lower error can be misleading if training and test examples reuse the same market history, if removing text does not actually remove all text-dependent computation, or if a model only learns the examples it was trained on. The later program therefore asked three connected questions: is the comparison valid, can the system learn the intended signal, and does any gain survive later dates?')
table(['Stage','What the team established','What the evidence means'],[
 ('Reproduction and extensions','GS-Fuse baseline; mixture-of-experts routing, Q-Former reading, cached embeddings and tracking.','A functioning starting system and extension work, not independent evidence of future forecasting gains.'),
 ('Evaluation repair','The midterm already reported that 90.7% of our old test events shared identical price windows with training. A screened chronological C1 split followed.','The overlap finding concerns our split. Zero audited shared cross-split bars does not certify retained news publication times.'),
 ('Controlled return experiments','Adaeze’s R0–R3 design, matched article substitutions, separate price/readout references, direction and small Treasury pilots.','Near-equal outputs at a checkpoint constrain that comparison; smoke tests and proposals are not accuracy findings.'),
 ('Research redesign','Dense price training, learned future tokens, full paragraphs, training diagnostics, semantic changes and past-only volatility scaling.','Tests distinct failure explanations. The final design changes several factors, so its result is a package comparison.'),
 ('Frozen new-period check','Methods fixed before scoring eight new 2026 announcement dates; metrics independently recomputed.','A conditional new-period check, with too few dates and unresolved source conditions for strict confirmation.')
],[1.15,2.75,2.6])
source('Full-history review, including the submitted midterm opening','report/final/meeting-brief/history-review.md')

page();contribution_case('en')

page();part('B  METHODS AND EVIDENCE');h('First understand exactly what is being predicted')
sub('One prediction example')
p('Suppose a Federal Reserve statement arrives at 2:00 p.m. We make a forecast at 2:05, assuming completed price bars are available when they close. The input contains 35 completed five-minute trading bars: 175 minutes of observed bars, potentially spanning market-closure gaps. The first five-minute response to the announcement is already visible to the system.')
p('We predict six cumulative changes from the 2:05 decision price: the values at 2:10, 2:15, 2:20, 2:25, 2:30 and 2:35. The main score uses the 20- and 30-minute horizons, meaning 2:25 and 2:35 in this example. It does not measure whether the model predicted the initial 2:00–2:05 reaction.')
table(['Term','Plain-language meaning'],[
 ('S&P 500 index','One market index representing a portfolio. This project’s price history is one index series, not a panel of 500 individual stocks.'),
 ('OHLC bar','Four prices over a time interval: open, highest, lowest and close. One five-minute bar summarizes those five minutes.'),
 ('Return','The change relative to a starting price. Our formal target is a cumulative log return, which is close to a percentage change for small moves.'),
 ('Basis point, or bp','One hundredth of one percent: 1 bp = 0.01%. A move from 6,000 to 6,006 is approximately +10 bp.'),
 ('MAE','Mean absolute error: average the size of prediction errors without allowing positive and negative errors to cancel. Lower is better. Predicting +10 bp when the outcome is −5 bp creates a 15 bp absolute error.'),
 ('Persistence','Predict that the price stays at its current value; in return space this is zero change. It is a necessary and often strong short-horizon reference, not a deliberately weak opponent.')
],[1.4,5.1])
sub('Why there are many price windows but few text events')
p('Sliding a history window along the index creates 205,201 permitted training windows. Neighboring windows share much of their input. Text supervision instead has 171 candidate training documents, of which 170 have eligible paragraph inputs. More overlapping price windows do not create more independent announcements.')
p('The latest reused development score covers 142 documents, 132 release instants and 119 distinct dates. Multiple documents or horizons on the same date must not be counted as equally many independent market experiments.')
source('Cohorts, target and sampling rules','experiments/volatility-semantic-innovation-v1/README.md')

page();h('How the revised forecasting system works')
fig('01-research-design.png','Figure 1. Forecast time is measured from the decision at release plus five minutes. Source versions and real-time bar availability remain conditional assumptions.',width=6.0)
explain('1. Read recent prices.', 'A linear input layer converts each bar into 128 numbers. Four Transformer blocks let different positions in the history exchange information. Attention is the mechanism that gives different input positions different weights.')
explain('2. Ask about six future positions.', 'The system learns one placeholder vector, copies it six times and adds a different temporal position to each copy. These prediction tokens contain no future prices. The Transformer updates them from the observed history; a linear final readout produces six forecasts.')
explain('3. Read the announcement in context.', 'Qwen3 Embedding-0.6B turns full paragraphs into 1,024-number vectors. Paragraph inputs preserve later content beyond a short prefix. When an eligible earlier announcement of the same type is available, the reader also receives its context and age. Availability is represented explicitly, alongside current/prior differences and paragraph order.')
explain('4. Learn a correction.', 'Price-conditioned future queries attend to the paragraphs. The text head predicts a residual: final forecast = fixed price/metadata reference + learned correction. A correction of zero is a valid candidate if later selection does not support changing the reference.')
explain('5. Handle changing market variability.', 'A scale computed only from recent prices adjusts for volatility, meaning how much prices have recently moved. “Past-only” describes the information clock here; it is not a claim of causal identification.')
source('Model definitions and fixed training protocol','experiments/volatility-semantic-innovation-v1/README.md')

page();h('Learning the training examples is not the same as forecasting later ones')
fig('02-fit-and-transfer.png','Figure 2. Observed beginning and ending errors, not a complete learning curve. Text fitting improves sharply while later selection worsens. This identifies a fitting-to-transfer gap, not its unique cause.')
table(['Dataset or decision','What it is used for'],[
 ('Training / fitting','The optimizer changes model weights to reduce errors on these examples.'),
 ('Selection','A later subset chooses a checkpoint, meaning a saved set of weights, under a fixed rule. The zero-correction checkpoint is included.'),
 ('Reused development','Data already inspected across experiments. Useful for diagnostics, but it cannot become a fresh test again simply by renaming it.'),
 ('Frozen later-date check','Choose methods and prediction rules before opening the new outcomes, then score without fitting or choosing a new winner.')
],[1.55,4.95])
p('The final native text run completed 200 passes and 800 updates. Its 20/30-minute training MAE fell from 27.129 to 2.568 bp, while selection MAE rose from 13.652 to 16.907 bp. Selection retained pass zero. This is evidence that this text path can fit data; it does not establish useful predictions on later events or prove that all possible training recipes have been exhausted.')
p('The program also checked tiny-sample fitting, gradients and input sensitivity. Synthetic tests insert a known learnable relationship and check whether training recovers it. Passing rules out some implementation failures; it does not establish a market signal.')
source('Training and selection results','results/volatility-semantic-innovation-v1/summary.md')

page();h('What the evidence does and does not support')
fig('03-frozen-evidence.png','Figure 3. Positive gain means lower MAE for the named candidate against its named reference. Intervals cross zero. The reused-development and eight-date samples are distinct; their difference was not itself tested for significance.')
sub('How to read an interval that crosses zero')
p('A positive point estimate is the observed average improvement in that sample. Its uncertainty interval includes a range of compatible effects under the stated resampling method. These exploratory intervals depend on that method. If the range crosses zero, the data do not resolve whether the candidate really improves the comparison. This is not proof of equal performance or proof that text contains no information.')
p('We resample consecutive date blocks rather than treating every overlapping window or document as independent. Even this cannot fix an extremely small event set: the new check has only eight dates, and its predeclared ten-date block confirmation is ineligible.')
sub('The central conclusion')
p('The final text and metadata corrections were rejected during earlier selection. The chosen paths therefore produce exactly the same forecasts as LocalPrice. Equality here follows from the selected zero correction; it is not a high-precision measurement that language has zero information.')
source('Paired results and interval definitions','results/fed-spx-conditional-forward-2026-v1/summary.md')

page();h('Keep these four comparisons separate')
table(['Comparison and sample','Observed result','Interpretation'],[
 ('Screened C1 R3, 2,236 events; all four OHLC channels and 140 forecast steps','Correct article 80.615; substituted article 80.618; zero return 80.487 bp MAE.','No resolved article-content advantage at this checkpoint. These long-horizon news scores cannot be ranked against the shorter Fed scores below.'),
 ('Reused Fed development, 142 documents and 119 dates','LocalPrice 18.118385 vs Persistence 18.525132 bp. Observed gain +0.406747 bp, or 2.20%.','Both five- and ten-date intervals cross zero. This development set was repeatedly inspected.'),
 ('New eight-date conditional check, fixed LocalPrice','LocalPrice 9.421733 vs Persistence 9.235015 bp. Gain −0.186718 bp.','The earlier positive point contrast did not recur. All leave-one-date-out average gains remain negative.'),
 ('Same eight dates, separate frozen no-price reference','Text + Metadata/Availability Ridge 9.101306 vs Metadata 9.674087 bp. Gain +0.572782 bp, or 5.92%.','An interesting secondary point estimate. Five-date interval [−0.305006, +1.450569] bp still crosses zero. This is neither pure text nor the main fusion system.')
],[1.65,2.4,2.45])
source('Screened R3 and paired controls','results/adaeze-screened-r3-h200-v2/summary.md')
source('Repeated-development model package','results/volatility-semantic-innovation-v1/summary.md')
source('Frozen later-date results and independent recomputation','results/fed-spx-conditional-forward-2026-v1/summary.md')
sub('What makes the secondary text result interesting?')
p('Its gain remains positive in both time halves and in every leave-one-date-out average. That consistency makes it worth investigating with more data. It does not remove the uncertainty interval, the small sample or the unresolved historical source versions. The frozen GlobalPrice reference also scored better than LocalPrice on these eight dates, but choosing it afterward would change the question after seeing the answer.')
sub('What did the data audit change?')
p('A 320-text audit found that 20 quarterly minutes were missing substantial SEP appendix material. Restoring it improved training fit but still selected zero correction. Targeted list/table extraction repairs and source checks also clarified gaps. The audit records eight unknown paragraph boundaries and one unresolved figure; exact release-time text versions remain uncertified. A completed audit does not mean every source is certified complete.')

page();part('C  THE FIVE-MINUTE PRESENTATION');h('A 4:45 storyboard for people who have never seen the project')
table(['Time','Say','Show'],[
 ('0:00–0:25','Question, motivation and team identity.','Title, Team 23 and all four names, Nicole first; one announcement/price example.'),
 ('0:25–1:00','We reproduced GS-Fuse and explored more selective fusion.','One simple gate diagram; define the gate before naming extensions.'),
 ('1:00–1:35','The evaluation needed repair.','Our old 90.7% window overlap and a chronological split illustration.'),
 ('1:35–2:20','Does the right article change the result?','Correct/substituted/zero-return R3 comparison; define MAE and bp.'),
 ('2:20–3:40','A substantial redesign addressed specific failure explanations.','Figure 1; distinguish 205k price windows from 171 text events. Use Figure 2 if time allows.'),
 ('3:40–4:25','Fitting did not establish later-date forecasting value.','Figure 3; distinguish the main package from the separate secondary text reference.'),
 ('4:25–4:45','Contributions, limits and next step.','Reliable comparisons, bounded findings and a larger release-time-traceable event set.')
],[1.05,2.65,2.8])
sub('Recording requirements supplied by the course')
p('Use screen-recording software. Begin with the project title, team name and all group members. The maximum is 5:00; content after 5:00 is ignored, and recordings above 5:10 are rejected. The suggested timing is flexible, but all high-level components must be addressed.')
p('Include the problem and motivation; relation to prior work; type of contribution; dataset, size and a representative example; preprocessing and assumptions; model inputs, outputs and design choices; metric and reference; evidence beyond one run; what worked or failed; at least one limitation; conclusions and next steps.')
sub('What to decide at the meeting')
p('Agree on the evaluation-and-text-value story, choose two of the three prepared figures for the main talk, assign speakers, confirm contributions and rehearse. Keep the 33-task table, most diagnostic IDs and training details in the report or backup material. The narration below is about 530 words; only an actual timed rehearsal verifies duration.')

script=(HERE/'narration.md').read_text();body=script.split('## Narration\n\n',1)[1].split('\n## Source crosswalk',1)[0].strip();paras=[x for x in body.split('\n\n') if x.strip()]
page();h('English narration — first half')
p('Display the complete title, Team 23 and the four names on the first screen. Read the prose below; the longer explanations in Part B are preparation notes, not extra spoken material.')
for x in paras[:4]:p(x)
page();h('English narration — second half')
for x in paras[4:]:p(x)
p('Delivery: pause briefly when moving from the old news task to the Fed task. Keep the +5-minute decision time and the distinction between reused development and the conditional new-period check. If the rehearsal is too long, remove secondary numbers before removing these distinctions.')

tasks=[
 ('A01','Inspect the actual network, loader, losses and curves'),('A02','Recompute prediction scale, correlation and errors'),('A03','Check trading calendars, bar times and label times'),('A04','Constant, median and calendar references; grouped errors'),('A05','Independent events, period coverage and prior exposure'),('A06','Fix hypotheses, metrics, development and stopping rules'),
 ('B01','Fit tiny samples and known synthetic signals'),('B02','Check inputs, hidden states, gradients and prediction tokens'),('B03','Compare last-completed-bar and embargoed inputs fairly'),('B04','Bounded batch-size and learning-rate comparisons'),('B05','Check loss targets and gradient influence'),('B06','Longer training, lower learning rates and fitting gaps'),
 ('C01','Ridge, GBDT and Transformer on permitted price windows'),('C02','Available features and multiple history scales'),('C03','Forward-time development with purged boundaries'),('C04','A fixed pretrained price reference'),('C05','Separate return information from risk information'),
 ('D01','Audit source, version and content for 320 stored texts'),('D02','Full paragraphs versus the 2,048-token prefix'),('D03','Lexical, category, numeric and policy probes'),('D04','Changes from earlier announcements of the same type'),('D05','Text, metadata and price references on the same events'),('D06','Separate initial reaction from subsequent forecasts'),
 ('E01','Joint MLP versus small cross-attention reader'),('E02','Six price-conditioned queries read announcement paragraphs'),('E03','Frozen price path versus top-layer adaptation'),('E04','Removal, past-only reassignment and unimodal references'),('E05','Paragraph removal and bounded numeric/directional edits'),
 ('F01','Qualified independent-confirmation data and candidate freeze'),('F02','One qualified forward confirmation with uncertainty'),('F03','Trading evaluation only when execution conditions are met'),('F04','Hypotheses, failure map, result tables and narrative'),('F05','Reproducible records, evidence and delivery')]
page();part('D  REFERENCE MATERIAL AND PROJECT LINKS');h('Original 33-task ledger — A to C')
p('“Bounded complete” means the specified diagnostic or audit was executed within its acceptance scope. It does not mean a successful forecaster or a complete answer to every related scientific question.')
table(['ID','Task in plain language','Disposition'],[(i,t,'Bounded complete') for i,t in tasks[:17]],[.6,4.45,1.45])
source('Original wording, acceptance criteria and evidence','docs/NEXT_PHASE_PLAN.md')
page();h('Original 33-task ledger — D to F')
table(['ID','Task in plain language','Disposition'],[(i,t,'Partial' if i in ('F01','F02') else 'Conditional N/A' if i=='F03' else 'Bounded complete') for i,t in tasks[17:]],[.6,4.45,1.45])
p('D01 records source unknowns rather than certifying historical availability. E05 closes a limited content diagnostic; two related policy edits cannot establish general semantic understanding. F01/F02 still need qualified sources and enough independent dates. The completed eight-date conditional check does not clear those requirements. F03 is not forced into a profit claim: the cash index is not itself a directly traded asset.')
source('Current dispositions and limits','docs/NEXT_PHASE_PLAN.md')

page();h('The final-report requirements need more detail than the video')
p('The supplied rubric specifies an 8–10-page final report and the required course template. The screenshot truncates the template URL; use the course’s original link rather than an invented address. This meeting guide is not that final report.')
table(['Rubric area','What the report needs and where the evidence fits'],[
 ('Problem and objectives','An accessible abstract, motivation and explicit quantitative/text-increment question, connected to the midterm question.'),
 ('Related work and background','Group event forecasting, time-series representations and text/fusion methods. Cite GS-Fuse, CAMEF, MOMENT and the actual text model; explain why each matters.'),
 ('Model and data','Separate the reproduction from the Fed redesign. Give input/output shapes, parameter counts, data citations, preprocessing, sampling and chronological splits.'),
 ('Metric, loss and optimization','Define log returns, units, event weighting, MAE and references. Specify neural losses, optimizer, batches, schedule and selection/refit rules; Ridge uses a distinct objective.'),
 ('Reproduction and experimental depth','Include our own baseline outputs, logs or metrics and several configurations organized by hypothesis. Queued work, tools and smoke tests are not completed accuracy experiments.'),
 ('Results and analysis','Show training and validation separately, one failure mode and one sensitivity/ablation comparison. Use fitting-versus-transfer, article replacement, appendix restoration and zero selection.'),
 ('Discussion and grounding','Connect claims to findings. Explain reused development, few dates, source timing and uncertainty. Crossing zero does not establish equivalence.'),
 ('Future work and conclusion','Summarize what was learned. Tie further work to limitations: more independent events, traceable release-time sources and a frozen comparison.'),
 ('Administrative requirements','References, member contribution breakdown, full AI-use disclosure with verification and corrected-error examples, and the GitHub link.'),
 ('Optional contributions','Clear, labeled visualizations and additional controlled analyses support the work; experiment quantity alone does not establish quality.')
],[1.6,4.9])

page();h('Technical appendix — enough detail to make the method precise')
counts=json.loads((HERE/'model-counts.json').read_text())
sub('Inputs, outputs and counted parameters')
table(['Module','Interface and count'],[
 ('Price Transformer','Input [B,4,35]; hidden width 128; four blocks, four attention heads and feed-forward width 512. One future token copied six times; linear input and final readout. '+f"{counts['Price']:,} parameters."),
 ('Metadata residual','15 input features; '+f"{counts['Metadata']:,} parameters."),
 ('Text residual','Paragraphs: 1,024 dimensions projected to 128; current/prior/difference context, order and age; two cross-attention blocks. '+f"{counts['TextResidual']:,} parameters."),
 ('Forecast outputs','Median [B,6] and quantiles [B,6,3]. B is the number of examples in a batch. Counts exclude frozen Qwen weights and non-parameter calibration buffers.')
],[1.45,5.05])
sub('Target and main metric')
p('For decision time t and horizon h minutes, y(i,h) = 10,000 × log[C(i,t+h) / C(i,t)]. C is the closing price and i identifies an event document. The primary MAE gives equal weight to horizons 20 and 30. Documents at the same release instant share total weight one.')
p('With event weights w(i), MAE = Σᵢ w(i)(|ŷ(i,20) − y(i,20)| + |ŷ(i,30) − y(i,30)|) / (2Σᵢ w(i)). Do not count overlapping windows or multiple release documents as independent event dates.')
sub('Training and checkpoint rules')
p('Native price training: 60 epochs, batch 2,048, 4,260 updates, AdamW learning rate 3×10⁻⁴. Native event training: 200 passes, batch 32, 800 updates, learning rate 10⁻³. Weight decay is 0.01 and gradient clipping is 1; warm-up/cosine schedules and checkpoint selection follow the fixed protocol.')
p('The neural objective combines six-horizon MAE with 0.25 times outer-quantile pinball terms, divided by a fixed training-period scale. Quantiles describe a predictive range; pinball loss penalizes an outcome on the wrong side of a chosen quantile. Width gradients are detached from the median representation so uncertainty fitting does not move its features through that branch.')
p('Full-training refits transfer the selected pass budgets, including zero if selected. They are not all 200-pass runs. “Frozen encoder” means its weights do not change; “frozen evaluation” means the methods and rules were fixed before outcomes were opened.')
source('Exact loss, schedule, interface and refit contract','experiments/volatility-semantic-innovation-v1/README.md')

page();h('Questions a new audience may ask')
table(['Question','Answer'],[
 ('Does this prove text is useless?','No. It limits the tested inputs, methods and periods. Uncertainty and source conditions remain.'),
 ('Why not just use a bigger network?','Capacity and training paths received bounded checks. Strong training fit with poor later selection motivates checking information and transfer, without proving one unique failure cause.'),
 ('Why so many windows but so few events?','The price windows repeatedly sample one index. Independent text announcements do not multiply when those windows overlap.'),
 ('Is 2.20% a success?','It is a point estimate on reused development, with intervals crossing zero. It did not recur in the eight-date LocalPrice comparison.'),
 ('Is the later 5.92% text gain a breakthrough?','It is a separate no-price text-plus-metadata reference, not the main fusion result. Its interval crosses zero and the cohort has only eight dates.'),
 ('What is a metadata reference?','A forecast using known event descriptors rather than paragraph meaning. It helps test whether an apparent text result merely reflects announcement type, timing or availability.'),
 ('What is a residual model?','Start from a reference forecast and learn an added correction. Choosing zero means this correction was not supported by the selection rule.'),
 ('Can attention weights explain the economic cause?','They describe what the system weighted. They do not by themselves establish an economic causal mechanism.'),
 ('Do 30 completed tasks mean the project is successful?','They mean 30 bounded checks were completed. Reliable incremental forecasting value and strict confirmation are different acceptance questions.')
],[2.0,4.5])
sub('AI-use disclosure and verified corrections')
p('AI assisted code review, implementation and execution, source investigation, metric recomputation, figures and writing. Verification used frozen hashes and input gates, baselines and paired controls, independent aggregate recomputation and cloud readback. Additional AI reviews are not independent human peer review.')
p('Meaningful corrections included Qwen end-of-input framing, a timestamp-unit conversion caught before new outcomes were opened, and extraction that omitted HTML lists and tables. These repairs support the reliability of the process; they do not automatically improve forecasting. Team members must understand and confirm the final report and recording.')

page();project_links('en')
page();h('Review checklist before recording and report submission')
sub('Scientific and audience checks')
p('The whole-history review distinguished predecessor work, proposals, merged implementation, smoke tests and measured results. Later source and metric checks preserved the distinction between screened C1, reused Fed development and the conditional new-period check. The English revision adds definitions, an explicit prediction clock and a separate technical appendix for readers new to the topic.')
p('Review perspectives include a first-time student audience, a course-grading reader and a skeptical research reader. These are AI-assisted editorial checks, not actual professor approval or a guarantee of marks. Corrections and verification status are retained with the sources.')
sub('Tasks the team must actually perform')
for x in ['Use the agreed author order and verify individual contribution descriptions; the historical submitted midterm remains unchanged.',
          'Select the figures and simplify slide text while preserving units, sample labels and the +5-minute decision clock.',
          'Read the narration aloud, time it, rehearse transitions and keep the complete recording within five minutes.',
          'Check audio, figure readability and the opening title/team/name slide in the recorded file.',
          'Use the course’s official submission location. A DOCX or a working deck is not a submitted video.',
          'For the report, use the required template, full citations, member contributions and an accurate AI-use disclosure.']:bullet(x)
source('Review corrections and evidence boundaries','report/final/meeting-brief/review-log.md')
d.save(HERE/'gs-fuse-presentation-discussion-en.docx')
print(HERE/'gs-fuse-presentation-discussion-en.docx')
