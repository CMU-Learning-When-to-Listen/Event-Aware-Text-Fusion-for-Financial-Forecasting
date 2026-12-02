#!/usr/bin/env python3
"""Fetch the original text of BLS news releases (Employment Situation, CPI, PPI) from the BLS archive.

BLS keeps each release as published at news.release/archives/<series>_<MMDDYYYY>.htm. Release dates come from
the BLS release-calendar index pages (bls.gov/bls/news-release/<series>.htm). Only the narrative opening of each
release is kept (up to the first data table); the text is written to a local JSONL (not committed: team rule,
no source text in git) with the URL, fetch time, SHA-256 of the raw page and of the text.

Releases are public documents; requests are sequential with a delay and an identifying User-Agent.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import urllib.request

from bs4 import BeautifulSoup

SERIES = {"empsit": "nfp_unemp_ahe", "cpi": "cpi_core_cpi", "ppi": "ppi_core_ppi"}
UA = "Mozilla/5.0 (research; zhaohanl@student.ubc.ca)"
MAX_CHARS = 8000


def get(url, retries=3):
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=45) as r:
                return r.read()
        except Exception as error:  # noqa: BLE001
            if attempt == retries - 1:
                raise
            time.sleep(3 * (attempt + 1))


def release_dates(series):
    html = get(f"https://www.bls.gov/bls/news-release/{series}.htm").decode("latin-1")
    found = sorted({m for m in re.findall(rf"{series}_(\d{{8}})\.(?:htm|txt)", html)}, key=lambda s: (s[4:], s[:4]))
    return found


def narrative(raw):
    soup = BeautifulSoup(raw, "lxml")
    pre = soup.find("pre")
    text = pre.get_text() if pre is not None else (soup.find(id="bodytext") or soup.body or soup).get_text("\n")
    text = re.sub(r"[ \t]+", " ", text.replace("\r", ""))
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    cut = re.search(r"\n\s*(?:Table\s+[A-Z0-9]+\.|Household Data\s*\n\s*_{5,}|_{20,})", text[500:])
    if cut:
        text = text[:500 + cut.start()]
    return text[:MAX_CHARS]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="JSONL output (appended; already fetched releases are skipped)")
    parser.add_argument("--first-year", type=int, default=2008)
    parser.add_argument("--last-year", type=int, default=2024)
    parser.add_argument("--delay", type=float, default=1.0)
    parser.add_argument("--series", default=",".join(SERIES), help="comma-separated subset of empsit,cpi,ppi")
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["series"], r["date"]) for r in map(json.loads, out.read_text().splitlines())}
    for series in args.series.split(","):
        dates = [d for d in release_dates(series) if args.first_year <= int(d[4:]) <= args.last_year]
        print(f"{series}: {len(dates)} releases", flush=True)
        for d in dates:
            iso = f"{d[4:]}-{d[:2]}-{d[2:4]}"
            if (series, iso) in done:
                continue
            url = f"https://www.bls.gov/news.release/archives/{series}_{d}.htm"
            try:
                raw = get(url)
            except Exception as error:  # noqa: BLE001
                print(f"  FAILED {url}: {error}", file=sys.stderr, flush=True)
                continue
            text = narrative(raw)
            row = {"series": series, "date": iso, "url": url, "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "raw_sha256": hashlib.sha256(raw).hexdigest(), "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                   "n_chars": len(text), "text": text}
            with out.open("a") as f:
                f.write(json.dumps(row) + "\n")
            time.sleep(args.delay)
    print("done", flush=True)


if __name__ == "__main__":
    main()
