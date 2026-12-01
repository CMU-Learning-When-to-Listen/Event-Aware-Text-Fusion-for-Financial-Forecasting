# Fit-only policy-edit feasibility

The fixed tokenizer produced identical original and edited content and framed token counts for all 10 numeric and all 8 directional candidates. None passed the conservative context and ambiguity gates, so these candidates are not ready for a controlled embedding or predictor comparison.

| Candidate | Count | Equal content and framed tokens | Context gate passed |
|---|---:|---:|---:|
| Fixed quarter-point fraction shift | 10 | 10 | 0 |
| `raise`/`lower` verb swap | 8 | 8 | 0 |

The checks use the nearest strictly earlier available same-kind fit statement, requiring its text cutoff and market instant to precede the current event and its market instant plus five minutes to precede the current cutoff. Rate comparisons use exact fractions. Candidates abstain for unavailable or unparseable prior rates, action/range inconsistency, multiple document-wide target-like patterns, or explicit change amounts. Reasons can overlap. In particular, a change amount may appear without “by”; the sole candidate passing an earlier, narrower amount check explicitly included such an amount and was rejected after that gap was corrected.

The document-wide pattern rule is deliberately broad: a second matching rate expression can refer to a different rate, so an abstention is not proof of an actual contradiction. The historical archive may omit earlier statements, and consistent action/range text does not establish a real-world policy surprise, publication-time provenance, or expected market direction. Equal token counts establish only a tokenization property. No edited text was encoded into model vectors, no model predictions or market outcomes were read, and E05 remains partial.

The pinned model tokenizer files and training-source hashes, software versions, analyzer source hash, and private row-audit hash are recorded in [provenance.json](provenance.json); aggregate counts and nonexclusive reasons are in [aggregates.json](aggregates.json).
