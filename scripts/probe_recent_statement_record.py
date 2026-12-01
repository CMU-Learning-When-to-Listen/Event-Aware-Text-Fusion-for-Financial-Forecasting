#!/usr/bin/env python3
"""Offline probe of five retained Fed statement/minutes pairs; no price data."""
import csv, hashlib, json, sys
from pathlib import Path
from bs4 import BeautifulSoup
sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_fomc_statement_versions as v
from audit_fed_text_versions import extract

# Current snapshots are UTF-8. Keep the parser explicit; the legacy verifier's
# html5lib dependency is not needed for these five current HTML documents.
v.soup = lambda data, declared_charset=False: BeautifulSoup(data, 'html.parser')
root = Path('downloads/fomc-pair-probe-v1')
rows = json.loads((root / 'ledger.json').read_text())
metadata = {r['source_url']:r for r in csv.DictReader(open('results/fed-recent-source-audit-v1/metadata.csv'))}
result=[]
for row in rows:
    a=(root / row['statement_sha256']).read_bytes()
    b=(root / row['minutes_sha256']).read_bytes()
    for data, key in [(a, 'statement_sha256'), (b, 'minutes_sha256')]:
        if hashlib.sha256(data).hexdigest()!=row[key]: raise ValueError('snapshot hash mismatch')
    for url in (row['statement_url'],row['minutes_url']):
        if url not in metadata: raise ValueError('unlisted official URL')
    current=v.policy_body(extract(a,'fomc_statement')[0]).splitlines()
    clock, paragraphs, layout=v.minutes_statement(b)
    recorded=v.policy_body(paragraphs).splitlines()
    eq=[x==y for x,y in zip(current,recorded)] if len(current)==len(recorded) else []
    result.append({k:row[k] for k in ('date','statement_url','minutes_url','statement_sha256','minutes_sha256','statement_body_sha256','minutes_body_sha256')} | {
        'clock':clock, 'layout':layout, 'current_paragraphs':len(current),
        'recorded_paragraphs':len(recorded), 'paragraph_equal':eq,
        'exact_normalized_body':bool(current) and current==recorded,
        'whole_page_matches_prior_statement_sha256':row['statement_sha256']==metadata[row['statement_url']]['source_sha256'],
        'whole_page_matches_prior_minutes_sha256':row['minutes_sha256']==metadata[row['minutes_url']]['source_sha256'],
    })
print(json.dumps(result,indent=2))
