# Editorial review and rubric tracker

Working notes accompanying [the first-pass manuscript](manuscript.md). Remove them from the submitted paper.

## DRAFT RUBRIC TRACKER: working material to remove before submission

Assessment of this first-pass manuscript, December 7, 2026. “Strong first pass” indicates that the required content and supporting evidence are present. Grades depend on the final submitted report. Human confirmation and template/page checks remain necessary. The table translates the live final-report rubric into checks that editors can update here.

| Rubric criterion | Current assessment | Where covered | Remaining action |
| --- | --- | --- | --- |
| Abstract | Strong first pass | Abstract | Authors confirm that wording and headline findings match the intended contribution. |
| Motivation & objectives | Covered; author review | Sections 1, 3 | The 5% target, comparator and outcome are now explicit in Section 1. Authors should confirm the stated motivation and scope. |
| Literature review | Covered; verify | Section 2; References | Verify final bibliography metadata and any missing essential related work. |
| Background: metric/baseline relevance | Strong first pass | Sections 2–3 | Check that non-experts can follow why no change and price-only are required. |
| Model diagrams, shapes, parameters | Strong first pass | Section 4; Figure 2; module table | Verify historical baseline details; final counts were recomputed from code. |
| Dataset, preparation & batch sampling | Covered; verify | Sections 3–4; cohort table | Owners check exact data-source provenance and chronological boundary dates. |
| Mathematical evaluation metric | Strong first pass | Section 3.2 | Typeset subscripts and equation symbols in the course template. |
| Loss & optimization | Strong first pass | Section 4.3 | Review detached-gradient wording against the training code; typeset the equation. |
| Experimental depth & iteration | Strong first pass | Sections 4–6 | Retain the decision sequence; shorten secondary diagnostics if space is tight. |
| AI policy: technical clarity | Covered; author check | Methods and discussion | Each author should explain their own technical subsection and replace unclear wording. |
| Baseline selection & evaluation | Strong first pass | Sections 2, 3, 5, 6.3 | Keep cohorts and metrics separate; do not reintroduce a cross-task leaderboard. |
| Implemented extensions / failure analysis | Strong first pass | Sections 4–6 | Confirm the final scope of any additional teammate study before adding it. |
| Original baseline reproduction output | Covered; strengthen | Section 5.1; original output links | Optionally embed an original training panel after checking its provenance; current draft gives original metrics and links. |
| Training & validation results | Strong first pass | Sections 5.3–5.4; Figures 4–5 | The full 21-checkpoint fitting/selection trajectory is now in Figure 4; verify its interpretation and final print size. |
| Error / failure case | Strong first pass | Sections 5.3, 6.1 | Authors may add a representative event if selected by a defensible rule; do not invent one. |
| Sensitivity / ablation | Strong first pass | Sections 5.2, 6.2; Figures 3, 6 | Keep small-pilot and package-comparison limits in captions. |
| Discussion: risks and input sensitivity | Strong first pass | Section 6 | Human scientific review of emphasis; keep unresolved alternatives distinct from findings. |
| AI policy: grounded claims | Strong first pass; verify | All source-linked results | Cross-check final edited numbers and avoid stronger causal claims than the evidence allows. |
| Future directions | Strong first pass | Section 6.4 | Choose the most informative next experiment; do not promise an unrun result. |
| Conclusion | Strong first pass | Section 7 | Approve the central negative-result framing in the authors’ own voice. |
| Bonus visualization (optional) | Supplied | Six figures; vector/source ZIP | Regenerate at final column width and inspect print legibility. |
| Bonus exploration (optional) | Supplied; selective | Section 6; companion evidence map | Extra studies are available; keep only those that support the argument. |
| Bibliography | Needs final verification | References [1]–[14] | Check exact metadata, source citations, style and template formatting. |
| Team contributions | Needs author confirmation | End matter | All authors confirm intellectual and implementation roles, including unrecorded work. |
| AI use disclosure | Needs author confirmation | End matter | Add exact tools/use per teammate and first-hand verification details; retain corrected-error examples. |
| GitHub link | Covered | Reproducibility paragraph | Replace evidence-snapshot reference with the actual final submission commit when ready. |
| Required 8–10 pages & template | Not yet complete | This is a Google Docs first pass | Transfer to required template; verify deadline and reference/appendix counting; check every final PDF page. |

## TA PERSPECTIVE: argument and clarity review

Working editorial assessment, December 7, 2026. Remove this section before submission. This is a critical reading of the draft, not an actual course staff evaluation or a grade prediction.

### What makes the study worth reading

The most convincing contribution is the attempt to determine whether a forecaster benefits from the actual announcement content. The reproduction audit, independent price references, article substitutions and zero-correction option address different ways that an apparent multimodal improvement can be misleading. The final training/selection trajectory gives the reader a concrete failure to examine. These are substantive research and implementation contributions even though the original forecasting target was missed.

The main presentation risk is breadth without a clear decision sequence. A reader can lose track of the question when the narrative moves through news, Treasury yields, Fed returns, several encoders and multiple cohort counts. The manuscript should make the final Fed experiment the central study, then use historical experiments to explain why the team chose that design.

### Likely questions from a reader outside the project

1. What exactly are you forecasting? The decision occurs five minutes after the release, when the first price reaction is already visible. The target is the subsequent return, scored at 20 and 30 minutes after that decision. The revised opening now gives the 2:00/2:05 example. Avoid describing this as predicting the entire announcement shock.

2. Why did the task change from news to Fed releases, and why include a Treasury pilot? The Fed task gives a specific release clock and a narrower text source. The Treasury pilot asks an architectural question on a different task. The revised transitions state the purpose of each experiment. Its performance cannot be used to rank candidates for the final equity task.

3. What did this team add beyond reproducing existing methods? Point to the audit, the matched comparisons and the explicit separation of price, metadata and text corrections. Explain the purpose of that separation before giving dimensions and equations. Describe the final architecture as an implemented combination of existing components; broader algorithmic novelty would require a stronger literature comparison.

4. How can the text branch be trained for 200 passes and still select zero? The team completed training and compared recorded checkpoints with the initial zero-correction forecast. The initial checkpoint had the lowest selection error. Training effort and the chosen checkpoint are different quantities. Section 4.3 now explains this directly.

5. Why are the final Price, Metadata and Text rows identical? They are the consequence of choosing zero corrections. They are not three independent demonstrations that text has no signal. Figure 4 contains the useful evidence about attempted text learning; earlier matched comparisons supply additional evidence from different recipes.

6. Why do the sample counts and error levels change? The 114/56 documents are used to fit and select event heads. The 170 documents are the full training population for the selected budgets. The 142 documents are eligible reused development; the eight 2026 dates are a later conditional check. The revised cohort explanation also distinguishes Figure 4's 13.652 bp starting error from the 18.118385 bp refitted development result.

7. Is the negative finding decisive? It establishes that the chosen training and selection procedures failed to yield a reliable gain in these settings. Small event samples, reused development, residuals generated without cross-fitting and uncertain historical versions limit a general conclusion about financial text. The separate favorable Ridge point estimate on eight dates should remain visible with its interval, rather than being hidden to simplify the story.

8. Does training/selection divergence prove memorization or market efficiency? It supports a failure-to-transfer finding. Document-specific fitting, temporal drift, weak conditional signal and residual mismatch remain competing explanations. A claim that prices absorb all useful text within five minutes requires the unrun fixed-target entry-time comparison.

### Highest-value remaining improvements

Priority 1: authors should approve one central contribution sentence and use it consistently in the abstract, introduction and conclusion. Suggested wording: “We test whether announcement content adds forecasting value beyond recent prices and release metadata, and document where the tested fusion recipes fail to transfer.”

Priority 2: make Figure 4 and Figure 5 the visual center of the report. Figure 4 now uses the recovered 21 recorded checkpoints. Figure 5 shows the uncertainty and reversal of the selected price contrast. Keep the information clock and architecture readable; move lower-priority diagnostic detail to an appendix if the 8–10-page limit requires it.

Priority 3: if a concrete failure example is added, define its selection rule first and inspect the actual release and forecast. A median-error event or a declared event category is easier to defend than a hand-picked dramatic case. Identify what the case illustrates and retain aggregate results as the basis for the conclusion.

Priority 4: select one future experiment and state competing outcomes in advance. For a forward-chained cross-fitted residual experiment, improved later selection would support residual mismatch as part of the explanation; continued failure would leave signal strength, sample size and representation choices open. The existing results already support an honest final report; additional experiments are optional.

Final quality judgment: the technical work is substantial, and the evaluation question is interesting. Its persuasiveness depends on clear comparisons and an accurate account of what was learned. Emphasizing the number of runs, the size of the language model or a dramatic causal explanation would weaken that account.

## AUTHOR REVIEW NOTES: remove before submission

The following tasks require author decisions or first-hand checks. Remove this section before submission. The companion plan contains the complete rubric and 26-question mapping.

### Human judgment or first-hand knowledge needed

- All four authors: confirm the contribution paragraph against what each person actually designed, implemented, ran and interpreted, including work outside GitHub. The author order is already recorded; the outstanding task is accurate role attribution and approval of the final account.

- Adaeze + Jessica: read the abstract, introduction and conclusion aloud. Decide whether they express the team's intended argument and reflect the final presentation. Rewrite any sentence whose meaning or evidence you find unclear.

- Jessica + Joye: use first-hand experiment knowledge to check that historical run labels and configuration names match what actually ran. In particular, confirm the old Q-Former/masking story and whether any private result contradicts the public summary. Add a source or narrow the claim if the missing record cannot be recovered.

- Domain/experiment owners: decide which hypotheses deserve emphasis: sample size, temporal drift, weak conditional signal, residual mismatch or architectural constraints. The causes remain unresolved. Clearly label explanations based on intuition or first-hand experience as hypotheses.

- Source owners: inspect original release downloads, timestamps or archival receipts that only you possess. Determine whether they substantiate exact release-time text. Where archival evidence is missing, retain the source uncertainty.

- Joye: decide whether to include the later daily CAMEF study in an appendix or leave it as future work. It is absent from the final linked deck and changes the task. Inclusion requires a verified branch, metric, comparison and limitation.

- Each author: record the AI tools and assistance you personally used, along with your verification procedures. Update the disclosure to include first-hand details that are absent from the repository.

- Final submitting teammate: verify the exact deadline and how references/appendices count toward 8–10 pages. Apply the required template, read every rendered page, collect author approval and submit through the course portal. Save the submission receipt.

### Additional work that can be delegated to an agent, if time permits

- Mechanical work: update citation metadata, transfer the draft to the required LaTeX template and regenerate figures at one-/two-column widths. Shorten repeated prose, verify figure/table numbering and check all links. An agent can assist with these tasks; the team should inspect the output.

- Optional new experiments: forward-chained cross-fitted residuals, a fixed-target entry-time comparison, prespecified large-move/sector analyses and an expectation-based surprise feature. Each requires a defined scientific design. The completed study can be reported with its current limitations.

- Recovered source: the full recorded MAE trajectory is now included in Figure 4 and the figure pack, with an aggregate CSV and provenance record. Use those files for further editing; additional model training is unnecessary.

## Working files: remove before submission

[Full manuscript draft](https://docs.google.com/document/d/1kat8xM-ztJn6KT4JajhVBFexK9kpX8kITiS410U_FIg/edit?usp=drivesdk)

[Evidence and writing-plan companion](https://docs.google.com/document/d/19pztHJjvUo5F7nkZ42N5gbll66vQzONh4RuuPbuNNaA/edit?usp=drivesdk)

[All six figures: PDF, SVG, PNG, source and data](https://drive.google.com/file/d/1kLbUmDHu4VMcfSSfcec0ZAZwTzP5Lndk/view?usp=drivesdk)

[Reusable graph-style skill ZIP](https://drive.google.com/file/d/19gqbO467XTNkJlzvzuHwbu9VUCKvMTU6/view?usp=drivesdk)

[Standalone SKILL.md](https://docs.google.com/document/d/1XEiB3lDng7YY4sIFJBPZDW0bF_DNXz_F/edit?usp=drivesdk&ouid=104684264300211341961&rtpof=true&sd=true)

[Plotted-value CSV](https://drive.google.com/file/d/1hUk8LiuCHLgC17uDlm5Po0C0i-K5nt_B/view?usp=drivesdk)

The planning companion covers the final deck, the shared English discussion brief, all 26 live Piazza followups and the complete rubric. This manuscript's rubric tracker follows Appendix A, with human review tasks after the table.
