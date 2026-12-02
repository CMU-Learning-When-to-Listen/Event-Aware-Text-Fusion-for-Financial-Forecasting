#!/usr/bin/env python3
"""Fetch the text of BEA news releases: GDP advance estimates and Personal Income and Outlays (PCE).

Release URLs come from the BEA news archive search (bea.gov/news/archive?title=...&page=N); the release date is the
"EMBARGOED UNTIL RELEASE AT ..., <weekday>, <date>" line printed in each release. Text kept: the release narrative up to
8,000 characters. Output is a local JSONL (not committed: no source text in git) with URL, fetch time and SHA-256.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import urllib.parse
import urllib.request

from bs4 import BeautifulSoup

UA = "Mozilla/5.0 (research; zhaohanl@student.ubc.ca)"
QUERIES = {"gdp_adv": ("gross domestic product", lambda slug: "advance-estimate" in slug and not re.search(r"state|county|industry|guam|samoa|virgin|puerto|mariana", slug)),
           "pce": ("personal income and outlays", lambda slug: slug.startswith("personal-income-and-outlays") and "revised" not in slug)}
DATE = re.compile(r"(January|February|March|April|May|June|July|August|September|October|November|December) (\d{1,2}), (\d{4})", re.I)
MONTHS = {m: i for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"], 1)}


def get(url, retries=3):
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=45) as r:
                return r.read()
        except Exception:  # noqa: BLE001
            if attempt == retries - 1:
                raise
            time.sleep(3 * (attempt + 1))


def enumerate_links(query, keep):
    links = []
    for page in range(80):
        url = ("https://www.bea.gov/news/archive?field_related_product_target_id=All&created_1=All&title="
               f"{urllib.parse.quote_plus(query)}&page={page}")
        found = sorted(set(re.findall(r"/news/(\d{4})/([a-z0-9-]+)", get(url).decode("utf-8", "ignore"))))
        if not found:
            break
        links += [(y, s) for y, s in found if keep(s)]
    return sorted(set(links))


def article_text(raw):
    soup = BeautifulSoup(raw, "lxml")
    node = soup.find("article") or soup.body
    text = re.sub(r"[ \t]+", " ", node.get_text("\n"))
    return re.sub(r"\n\s*\n+", "\n", text).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--first-year", type=int, default=2008)
    parser.add_argument("--last-year", type=int, default=2024)
    parser.add_argument("--delay", type=float, default=1.0)
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["url"] for l in out.read_text().splitlines()} if out.exists() else set()
    for series, (query, keep) in QUERIES.items():
        links = [(y, s) for y, s in enumerate_links(query, keep) if args.first_year <= int(y) <= args.last_year + 1]
        print(f"{series}: {len(links)} candidate releases", flush=True)
        for year, slug in links:
            url = f"https://www.bea.gov/news/{year}/{slug}"
            if url in done:
                continue
            try:
                raw = get(url)
            except Exception as error:  # noqa: BLE001
                print(f"  FAILED {url}: {error}", file=sys.stderr, flush=True)
                continue
            text = article_text(raw)
            at = re.search(r"embargoed", text, re.I)
            m = DATE.search(text[at.start():at.start() + 250]) if at else DATE.search(text[:2500])
            if not m:
                print(f"  NO DATE {url}", file=sys.stderr, flush=True)
                continue
            iso = f"{m.group(3)}-{MONTHS[m.group(1).capitalize()]:02d}-{int(m.group(2)):02d}"
            if not args.first_year <= int(iso[:4]) <= args.last_year:
                continue
            start = text.find("EMBARGOED")
            body = text[start if start >= 0 else 0:][:8000]
            row = {"series": series, "date": iso, "url": url, "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "raw_sha256": hashlib.sha256(raw).hexdigest(), "text_sha256": hashlib.sha256(body.encode()).hexdigest(),
                   "n_chars": len(body), "text": body}
            with out.open("a") as f:
                f.write(json.dumps(row) + "\n")
            time.sleep(args.delay)
    print("done", flush=True)


if __name__ == "__main__":
    main()
