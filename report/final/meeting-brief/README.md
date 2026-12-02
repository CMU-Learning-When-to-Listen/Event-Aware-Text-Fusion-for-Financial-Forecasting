# Five-minute presentation discussion brief

Use `gs-fuse-presentation-discussion.docx` for the team discussion. It covers the whole-project research trajectory, a 4:45 target storyboard and 530-word English narration, three display figures, the original 33-task dispositions, a final-report rubric/evidence map and review corrections. It is a meeting brief, not the final 8–10-page course report or a submitted video.

The video is due December 4, 2026, 6:00 PM EST and must not exceed five minutes. The opening slide must show the project title, Team 23 and all four member names. Rehearse and time the recording; word count alone does not establish duration.

`figures/` contains matched 16:9 PNG, SVG and PDF versions. Use PNG for a quick insertion and SVG/PDF when editable scaling is useful. Source data and limitations are retained on each figure. The plotted two-endpoint training segments are not complete learning curves. The external-period check remains conditional, and the positive text point estimate is secondary and unresolved.

Rebuild the figures with `python build_figures.py` in an environment with Matplotlib. Rebuild the DOCX with the Codex bundled Python and `python-docx` via `python build_brief.py`. Model parameter counts are in `model-counts.json`; they count constructor parameters with dimension-equivalent unit calibration, excluding frozen embeddings and calibration buffers. Native document styles and real hyperlinks are preserved.

For rendering, use the bundled documents renderer and bundled LibreOffice. In an isolated headless font configuration, explicitly make a local Chinese font available through `FONTCONFIG_FILE`; no fonts are distributed here. The final artifact is visually reviewed page by page for glyphs, image visibility, clipping and pagination. Keep intermediate render files private.

Scientific scope: 30 bounded task acceptances are complete, F01/F02 remain partial strict-confirmation tasks and F03 is conditionally inapplicable. Do not describe this as 33/33 or a reliable incremental text gain. See `history-review.md`, `review-log.md` and the linked result packs for claim boundaries and actual review corrections.
