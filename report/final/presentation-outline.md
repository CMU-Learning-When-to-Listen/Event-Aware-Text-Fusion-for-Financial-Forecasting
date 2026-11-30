# Final presentation: working outline

1. Question: does the model benefit from correctly matched event text?
2. Why the protocol changed: chronological C1 separation, article-date screen,
   frozen inputs. State unknown publication times plainly.
3. Model and controlled comparisons: price reference, R0–R3 components,
   Q-Former and MoE with a matching R3 reference. Keep old split results separate.
4. First full finding: real and shuffled articles perform almost identically
   for the screened price checkpoint. Reuse the saved table/figure and counts.
5. Return and architecture results: insert owner-verified packs when available;
   no placeholder scores or unfinished jobs presented as findings.
6. Interpretation: which claims the evidence supports, and which remain open.
7. Limitations and conclusion: one seed, timing uncertainty, inference controls,
   overlap-aware uncertainty and reproducibility.

Use the same numeric source as the paper. Agree on speaking time and exact
course presentation format/deadline with the team. Draft/rehearse before the
first week of December; no precise course deadline is asserted here.


## Research reset briefing — current evidence

- **Question:** Can release-available Fed text improve short-horizon SPX return MAE beyond price and known event metadata? The incremental advantage remains unestablished.
- **What we learned:** Matched direct text references on reused validation did not resolve an advantage. The joint reader selected zero updates, so its identical forecasts do not measure a nonzero text effect. Fixed convex linear fits passed numerical optimization checks; that does not settle neural trainability or all language representations.
- **What is still unknown:** Current official text is a conditional dated-current source, not certified release-day bytes. The [version audit](../../results/fed-text-version-information-v1/summary.md) verified one same-day capture 608 seconds after release out of 31 sources; normalized paragraphs and numeric occurrences match, but no release-time or five-minute version is verified. PDF checks are partial. Text availability, source version, candidate-dependent precision and independent price support remain open.
- **Decision:** Keep the old validation and exposed reserved Fed period as development evidence. Freeze the candidate, full support, timing assumptions and comparison under the [confirmation rules](../../docs/CONFIRMATION_EVALUATION_RULES.md) before accessing new outcomes. SPY is a separate instrument from cash SPX. No confirmation score exists.
- **Evidence for slides:** Use the [generated evidence table](evidence-table.md); do not compare training-fold selection scores with reused-validation scores or present either as confirmation.
