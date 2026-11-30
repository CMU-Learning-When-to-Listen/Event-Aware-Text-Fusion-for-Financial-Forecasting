#!/usr/bin/env python3
"""Verify previously retrieved Fed snapshots offline; never accesses the network."""
import argparse, csv, hashlib, json
from pathlib import Path
from audit_recent_fed_sources import release_evidence, minutes_release_evidence

def snapshot(digest, directories):
    if len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest): raise ValueError('invalid SHA-256')
    paths=[d/digest for d in directories if (d/digest).is_file()]
    if not paths: raise ValueError('snapshot missing')
    data=paths[0].read_bytes()
    if hashlib.sha256(data).hexdigest()!=digest: raise ValueError('snapshot SHA-256 mismatch')
    return data

def verify_row(row, directories):
    if row['status']!='200': raise ValueError('source status is not 200')
    # Verify both the original content page and the dated release page.
    snapshot(row['source_sha256'],directories)
    data=snapshot(row['release_evidence_sha256'],directories)
    if row['type']=='fomc_statement':
        if row['release_evidence_url']!=row['source_url'] or row['release_evidence_sha256']!=row['source_sha256']: raise ValueError('statement source mismatch')
        date,time=release_evidence(data,'fomc_statement')
    elif row['type']=='fomc_minutes':
        date,time,meeting=minutes_release_evidence(data)
        if meeting!=row['source_url'] or row['mapping_status']!='matched': raise ValueError('meeting link mismatch')
    else: raise ValueError('unexpected event type')
    if not date or not time or date!=row['official_body_release_date'] or time!=row['official_body_release_time'] or date!=row['planned_release_date']: raise ValueError('release evidence mismatch')
    return date

def verify(metadata, directories):
    with metadata.open(newline='') as f: rows=list(csv.DictReader(f))
    if len(rows)!=31 or sum(r['type']=='fomc_minutes' for r in rows)!=16 or sum(r['type']=='fomc_statement' for r in rows)!=15: raise ValueError('unexpected metadata population')
    if len({r['source_url'] for r in rows})!=31 or len({r['release_evidence_url'] for r in rows})!=31: raise ValueError('duplicate source or release URL')
    dates=[verify_row(row,directories) for row in rows]
    cutoff={}
    for threshold in ('2025-06-06','2026-04-20'):
        selected=[(r,d) for r,d in zip(rows,dates) if d>threshold]
        cutoff[threshold]={'candidate_rows':len(selected),'unique_planned_dates':len({d for _,d in selected}),'statements':sum(r['type']=='fomc_statement' for r,_ in selected),'minutes':sum(r['type']=='fomc_minutes' for r,_ in selected),'verified_body_date_time':len(selected)}
    return {'fomc_rows':len(rows),'dated_official_body_time':len(dates),'minutes_exact_meeting_link_matched':sum(r['type']=='fomc_minutes' for r in rows),'body_date_mismatches':0,'release_day_archived_bytes_verified':0,'cutoff_counts_strictly_after':cutoff}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('metadata',type=Path);p.add_argument('output',type=Path);p.add_argument('snapshot_dirs',type=Path,nargs='+');a=p.parse_args()
    if a.output.exists(): raise SystemExit('output exists; refusing overwrite')
    result=verify(a.metadata,a.snapshot_dirs)
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__': main()
