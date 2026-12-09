# Local cleanup recovery archive, December 9, 2026

This archive preserves 18 historical presentation and recording-plan PDF drafts before removing their local rendered-page previews. The PDF files are archival working drafts; use the final report and submitted presentation for current claims. `manifest.json` records the exact SHA-256 of each draft.

The report, figure sources, training histories, and previously recovered research notes remain in the earlier `research-local-recovery-2026-12-08` tag. Editable presentation sources remain in this branch under `report/final/meeting-brief` and `report/final/presentation/script-and-slide-plan`.

## Reproducing deleted disposable files

- Render a retained PDF with `pdftoppm -png -r 150 input.pdf page` to produce new page previews.
- The removed font cache can be rebuilt by the installed font tools.
- The two requirements files pin the project-specific packages found in the removed dependency installations. The convex environment used Python 3.11.11 with system site packages enabled. These files are a record of the removed local additions, not a complete portable environment lock.
- A clean checkout of this archive tag restores the removed temporary Git worktree content.

Only generated previews, font cache, third-party package installations, and a clean temporary archive worktree were approved for deletion. Original project data and the four older iCloud-backed project folders were retained because some cloud-only files could not be read. Private data and local path inventories are kept separately in Nicole's private recovery backup.

This archive is separate from the cleaned main branch. It does not restore old research files into main.
