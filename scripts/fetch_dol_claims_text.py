#!/usr/bin/env python3
"""Fetch the original Department of Labor weekly unemployment-insurance claims news release (PDF) and keep its narrative.

Release dates are the dates of the 'Unemployment Claims' rows in the Forex Factory calendar (local date, Thursdays; a
holiday shift is handled by trying the day before and after). URL pattern: https://oui.doleta.gov/press/<year>/<MMDDYY>.pdf.
Only the first page's text (up to 3,000 characters, the narrative before the tables) is kept, in a local JSONL (not committed).
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request

import pandas as pd
import pypdf

UA = "Mozilla/5.0 (research; zhaohanl@student.ubc.ca)"


def fetch(url):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            time.sleep(3 * (attempt + 1))
        except Exception:  # noqa: BLE001
            time.sleep(3 * (attempt + 1))
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calendar", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--first-year", type=int, default=2008)
    parser.add_argument("--last-year", type=int, default=2024)
    parser.add_argument("--delay", type=float, default=0.8)
    args = parser.parse_args()
    cal = pd.read_csv(args.calendar, dtype=str, usecols=["DateTime", "Currency", "Event"])
    cal = cal[(cal.Currency == "USD") & (cal.Event == "Unemployment Claims")]
    dates = sorted(set(pd.to_datetime(cal.DateTime.str[:10])))
    dates = [d for d in dates if args.first_year <= d.year <= args.last_year]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["date"] for l in out.read_text().splitlines()} if out.exists() else set()
    print(f"{len(dates)} claims dates", flush=True)
    for d in dates:
        if d.strftime("%Y-%m-%d") in done:
            continue
        raw, used = None, None
        for shift in (0, 1, -1):
            day = d + pd.Timedelta(days=shift)
            url = f"https://oui.doleta.gov/press/{day.year}/{day.strftime('%m%d%y')}.pdf"
            raw = fetch(url)
            if raw:
                used = (url, day)
                break
        if not raw:
            print(f"  MISSING {d.date()}", file=sys.stderr, flush=True)
            continue
        try:
            first = pypdf.PdfReader(io.BytesIO(raw)).pages[0].extract_text()
        except Exception as error:  # noqa: BLE001
            print(f"  PDF ERROR {used[0]}: {error}", file=sys.stderr, flush=True)
            continue
        text = re.sub(r"[ \t]+", " ", first).strip()[:3000]
        row = {"series": "claims", "date": d.strftime("%Y-%m-%d"), "url": used[0], "url_date": used[1].strftime("%Y-%m-%d"),
               "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "raw_sha256": hashlib.sha256(raw).hexdigest(),
               "text_sha256": hashlib.sha256(text.encode()).hexdigest(), "n_chars": len(text), "text": text}
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        time.sleep(args.delay)
    print("done", flush=True)


if __name__ == "__main__":
    main()
