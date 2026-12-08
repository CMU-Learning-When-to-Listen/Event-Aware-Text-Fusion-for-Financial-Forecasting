# December 7 first-pass report and figure source

This is the versioned backup of the first-pass Google Doc, its editorial review, and the six report figures. It is a draft for the authors to revise and transfer to the required course template. The agreed order is Yuening Lyu (Nicole), Adaeze Ilodianya (Adaeze), Ziyun Chen (Jessica), and Zhaohan Liu (Joye).

- [Manuscript](manuscript.md): full prose, references, native-table contents and figure links.
- [Rubric and editorial review](editorial-review.md): working material to remove before submission, including likely reader questions and remaining author checks.
- [Rendered PDF](Full-Paper-First-Pass-with-Rubric.pdf): the 20-page Google Docs export, including working material. This is not the final 8–10-page course submission.
- [Six figures](figures): SVG, PNG and vector PDF versions.
- [Figure data](figure-data.csv), [captions and source map](figure-catalog.json), and [plot generator](build_figures.py).
- [Reusable graph-style skill](team23-report-figures/SKILL.md) and its [helper](team23-report-figures/scripts/plot_style.py).
- [Recovered training histories](training-curve-index.json): 15 additional numeric histories linked to their existing result packs, with source hashes. These are existing runs, not new experiments.

The text preserves the distinctions between checkpoint selection, repeatedly used development, and the conditional eight-date check. The selected event corrections remain zero. No new training, reserved test evaluation, or stronger scientific conclusion was introduced for this archive.

## Reproduce the figures

From the repository root, with Python, NumPy, Matplotlib and Pillow installed:

```sh
python report/final/first-pass-2026-12-07/build_figures.py --repo .
python report/final/first-pass-2026-12-07/verify_archive.py
```

Figure 4 uses 21 actual fitting/selection measurements, every ten passes including pass zero, recovered from the verified original text-stage history. It supersedes the initial two-endpoint figure. The [compact CSV](source-evidence/native-text-learning-curve.csv) and [provenance](source-evidence/native-text-learning-curve-provenance.json) are sufficient to redraw it. The complete numeric histories are under the existing `results/.../training-curves` directories. Missing measurements are not interpolated into observations, and no smoothing is applied.

## Live working copies

- [First-pass Google Doc](https://docs.google.com/document/d/1kat8xM-ztJn6KT4JajhVBFexK9kpX8kITiS410U_FIg/edit)
- [Evidence and writing-plan companion](https://docs.google.com/document/d/19pztHJjvUo5F7nkZ42N5gbll66vQzONh4RuuPbuNNaA/edit)
- [Drive artifact folder](https://drive.google.com/drive/folders/1GwXDcZguYZZAmyY1-kELIoBrvE4wN7NN)

The companion retains the detailed class-discussion context in Drive. Private forum exports, authentication records, raw market/text inputs, per-event predictions, model weights, caches, temporary renders and third-party paper PDFs are excluded from this Git archive.

The Google Doc is the current editing surface for this first pass. `source.json` records the exact backed-up revision. Future substantive changes should be copied back here before a submission version is recorded.
