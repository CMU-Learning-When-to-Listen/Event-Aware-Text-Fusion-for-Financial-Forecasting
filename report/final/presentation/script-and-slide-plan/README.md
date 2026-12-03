# Recording script and eight-slide production handoff

Use `gs-fuse-recording-script-and-slide-plan.docx` to prepare the final presentation. This is a new English copy, not an edit to the shared Google Doc. It integrates the original team reproduction/extensions, Nicole's Fed research program, and Joye/Zhaohan's separate daily-market follow-up.

The 663-word script uses everyday language and targets approximately 5:10 at 128 words per minute before pauses. That is a rehearsal length, not an acceptable final submission duration or a measured recording. The course maximum remains five minutes. Two optional cuts remove 41 words; actual timed rehearsal remains necessary.

The 11-page guide contains the full script, exact visible text and visual instructions for eight slides, three embedded display figures, source links, a cut list, and a copy-ready request for a new slide-making chat. The agreed author order is Yuening Lyu (Nicole), Adaeze Ilodianya (Adaeze), Ziyun Chen (Jessica), Zhaohan Liu (Joye). No PPT or video is represented as created or submitted.

`content.json` contains the script and slide wording. `figure-data.json` contains the committed training curve and the derived daily display values. `assets/` supplies PNG, SVG and PDF versions of the method diagram, restored-text training curve, and masked-text daily result. Rebuild with the bundled Python and `python-docx` using `build_document.py`; use a Matplotlib environment for `build_figures.py`. The document builder reuses the native Word layout under `report/final/meeting-brief/`.

Joye's evidence is pinned to `f6760f6e3954743627580eaece3643ab81dd2b13`, on the reviewed `joye/post-announcement-volatility` branch. This handoff cites and plots committed aggregates without merging her experiment branch or independently rerunning private predictions. The masked-text daily result is a separate exploratory setting, not confirmation of the minute-level Fed task. Reported intervals do not address all reused-validation and source-timing risks. Controls have different selection rules, retained in the notes and figure.

**Metric correction:** the new Fed figure uses the complete latest restored-text curve and correctly identifies `mae_20_30_bp`. The earlier meeting-pack training graphic incorrectly labeled its displayed error as a six-horizon mean. Use this new figure for slide production. Earlier documents and the shared Google Doc are preserved; this correction is explicit, not silently applied to their history.

Verification and any cloud-export receipt are retained alongside this file. No new research runs, task-completion claims, raw-data backups or weight/cache uploads are part of this editorial handoff.

The [new essential DOCX export](https://drive.google.com/file/d/1mZdojWvsKC7tLJv0KE-_XvBe2lA2LDSW/view) is stored in Drive’s existing 03 Presentation folder. Its 863,290 bytes were redownloaded and SHA-256 matched to the local original and Drive metadata. Only this Word file was added to Drive; no figure/cache/weight duplication. See drive-export-verification.json.
