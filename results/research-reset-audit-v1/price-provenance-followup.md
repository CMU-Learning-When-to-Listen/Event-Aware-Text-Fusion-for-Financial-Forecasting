# Original price-file provenance follow-up

The frozen project `SP500.csv` is byte-identical to the file in the dataset ZIP
linked by the original GS-Fuse repository: SHA-256
`6a873b1d72d27f9188c6bf12acb756775916be8ed9ff42d9e9dd98028f68de2a`,
22,324,663 bytes. This establishes upstream file lineage. It does not supply the
data vendor, timezone or meaning of each timestamp. A03 remains partial.

## Evidence checked on November30,2026

- The [GS-Fuse paper, section6.1.1](https://arxiv.org/html/2605.28520) attributes
  the five-minute financial series to CAMEF. The [repository README](https://github.com/lakebodhi/GS-FUSE)
  instead describes CAMEF event data combined with FNDPID financial series.
  The supplier attribution therefore cannot be settled from these descriptions.
- The [CAMEF paper, section4.1 and appendixB](https://arxiv.org/html/2502.04592)
  describes the five-minute SPX collection but does not identify the vendor or
  bar timestamp convention in the checked sections.
- The [upstream ZIP](https://drive.google.com/file/d/1fH436rkOHVYIG2JPROrFTXXemnY7JPdB/view)
  has260,350,898 bytes and151,979 directory/file entries. The inspected standard
  README/metadata/source-document filenames are absent. File extensions comprise
  139,688 text files and five CSVs, excluding directory entries.
- Its `Dataset/series/SP500.csv` matches the frozen project file's exact size
  and SHA-256. The other CSVs are INDU, NASDAQ, USGG1M and USGG5YR. ZIP member
  dates are archive metadata, not evidence about market-data timestamps.
- Local backup/reproduction manifests preserve the same hash and copy lineage,
  but none of the inspected records contains supplier/export settings.

The previous [price-alignment audit](../../docs/updates/2026-11-22-fed-price-alignment.md)
provides empirical support for New York wall time and bar-start interpretation.
That remains an inference. The outstanding evidence is the original supplier's
export settings or authoritative timestamp documentation. No price values were
parsed, no forecasts were evaluated and no reserved outcomes were constructed
in this provenance check. No message was sent to the original authors.

The compact [archive metadata report](upstream-price-archive.json) preserves the
observed identity. The full archive hash was not computed. Reproduce from a
locally downloaded original archive without decoding price rows:

```sh
python scripts/inspect_upstream_price_archive.py \
  --archive GS-FUSE_Dataset.zip --out upstream-price-archive.json
```
