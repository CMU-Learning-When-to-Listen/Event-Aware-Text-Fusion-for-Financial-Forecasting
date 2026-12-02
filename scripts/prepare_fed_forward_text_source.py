#!/usr/bin/env python3
"""Capture current official Fed pages privately and freeze matched forward bodies.

Current bytes are not certified release-time bytes. No market data is read.
"""
import argparse
import csv
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse
import requests
from scripts.verify_fomc_statement_versions import soup, paragraphs, norm_para, policy_body
from scripts.verify_minutes_speech_versions import WEB_ONLY
from scripts.redecide_fed_document_versions import EXTRA_WEB_ONLY
from scripts.audit_recent_fed_sources import release_evidence
from scripts.audit_fed_text_versions import extract

IDS=('min_20260429','stmt_20260617a','min_20260617','stmt_20260729a','min_20260729','stmt_20260916a','min_20260916','stmt_20261028a')
V1_PRODUCER_SHA='0e72274e3cf1040c0d179a41243b513b4a2ac6504b03676bd9cf3756ecdfa410'
V1_TEXT_SHA='d112b818450e6b42ec7266877e3b2cee31b04dc019a078e7bd43138bd4ff36dd'
V1_METADATA_SHA='0f4f87a38af265ca96f1371cb438a95bb443c9b989d8249a55d7a3d492ecf035'

def sha(b):
    return hashlib.sha256(b if isinstance(b,bytes) else b.encode()).hexdigest()

def body(data, kind):
    page=soup(data)
    selector='#article > div.col-sm-8:not(.heading)' if kind=='fomc_statement' else '#article'
    boxes=page.select(selector)
    if len(boxes)!=1: raise ValueError('ambiguous article body')
    box=boxes[0]
    for sup in box.select('sup'): sup.decompose()
    ps=paragraphs(box)
    if kind=='fomc_statement': text=policy_body(ps)
    elif kind=='fomc_minutes':
        kept=[p for p in ps if not WEB_ONLY.match(p) and not EXTRA_WEB_ONLY.match(p)]
        kept=[re.sub(r'\s*(Return to (text|top)|\((PDF|HTML)\))\s*',' ',p,flags=re.I) for p in kept]
        text='\n'.join(q for q in (norm_para(p) for p in kept) if q)
    else: raise ValueError('unexpected event type')
    if len(text)<=500: raise ValueError('unexpectedly short body')
    return text,selector,len(ps)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('roster','audit-metadata','previous','out'): ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    if sha((a.previous/'source.jsonl').read_bytes())!=V1_TEXT_SHA or sha((a.previous/'metadata.json').read_bytes())!=V1_METADATA_SHA or sha((a.previous/'executed-producer-v1.py').read_bytes())!=V1_PRODUCER_SHA: raise ValueError('v1 provenance mismatch')
    old=[json.loads(x) for x in (a.previous/'source.jsonl').read_text().splitlines()]
    if tuple(r['event_id'] for r in old)!=IDS: raise ValueError('v1 order')
    roster=json.loads(a.roster.read_text())['candidates']; audit=list(csv.DictReader(a.audit_metadata.open()))
    byurl={r['source_url']:r for r in audit}
    if len(audit)!=31 or len(byurl)!=31 or len(roster)!=30 or any(r['source_url'] not in byurl for r in roster): raise ValueError('metadata mismatch')
    meta=[{'event_id':r['event_id'],'event_type':r['type'],'market_et':r['release_et']} for r in roster]
    extra=[r for r in audit if r['source_url'] not in {x['source_url'] for x in roster}]
    if len(extra)!=1 or extra[0]['planned_release_date']!='2026-11-18': raise ValueError('unexpected extra release')
    meta.append({'event_id':'min_20261028','event_type':'fomc_minutes','market_et':'2026-11-18T14:00:00-05:00'})
    metadata=(json.dumps(meta,indent=2,sort_keys=True)+'\n').encode()
    if sha(metadata)!=V1_METADATA_SHA: raise ValueError('31-row metadata differs from v1')
    selected=[next(r for r in roster if r['event_id']==i) for i in IDS]
    a.out.mkdir(mode=0o700,parents=True,exist_ok=False); (a.out/'html').mkdir(mode=0o700)
    def fetch(r):
        url=r['source_url']; u=urlparse(url)
        if u.scheme!='https' or u.hostname!='www.federalreserve.gov' or u.query or u.fragment: raise ValueError('unexpected source URL')
        response=requests.get(url,timeout=30,headers={'User-Agent':'Mozilla/5.0 (compatible; research source audit)'},allow_redirects=False)
        response.raise_for_status()
        if response.status_code!=200: raise ValueError('unexpected HTTP status')
        data=response.content; (a.out/'html'/ (r['event_id']+'.html')).write_bytes(data)
        prior=byurl[url]; date,clock=release_evidence(data,r['type'])
        if not ((r['type']=='fomc_minutes' and prior['official_body_release_date']==r['release_et'][:10]) or (date==r['release_et'][:10] and clock.startswith('2:00 p.m.'))): raise ValueError('release date/time mismatch')
        text,selector,n=body(data,r['type'])
        previous=[x for x in meta if x['event_type']==r['type'] and datetime.fromisoformat(x['market_et'])<datetime.fromisoformat(r['release_et'])]
        p=max(previous,key=lambda x:(x['market_et'],x['event_id']))
        gap=(datetime.fromisoformat(r['release_et'])-datetime.fromisoformat(p['market_et'])).total_seconds()/86400
        row={'event_id':r['event_id'],'event_type':r['type'],'market_et':r['release_et'],'model_text':text,'model_text_sha256':sha(text),'source_url':url,'source_html_sha256':sha(data),'previous_event_id':p['event_id'],'previous_gap_days':gap}
        review={'event_id':r['event_id'],'source_url':url,'source_html_sha256':sha(data),'prior_audit_html_sha256':prior['source_sha256'],'matches_prior_audit_html':sha(data)==prior['source_sha256'],'release_date':date,'release_clock':clock,'parser':'html5lib UTF-8-sig','selector':selector,'raw_paragraphs':n,'output_paragraphs':len(text.splitlines()),'prior_audit_paragraphs':len(extract(data,r['type'])[0]),'model_text_chars':len(text),'model_text_sha256':sha(text),'prior_same_kind_event':p['event_id'],'previous_gap_days':gap}
        return row,review
    with ThreadPoolExecutor(max_workers=4) as pool: results=list(pool.map(fetch,selected))
    rows=[r for r,_ in results]; reviews=[r for _,r in results]
    mismatches=[r['event_id'] for r,o in zip(rows,old) if r['model_text'].encode()!=o['model_text'].encode()]
    comparison={'v1_source_sha256':V1_TEXT_SHA,'v1_executed_producer_sha256':V1_PRODUCER_SHA,'v1_html_capture_limitation':'HTML bytes were not retained; recorded v1 HTML hashes cannot be independently reproduced.','body_mismatches':mismatches,'rows':reviews}
    if mismatches:
        (a.out/'comparison.json').write_text(json.dumps(comparison,indent=2,sort_keys=True)+'\n')
        raise ValueError('body differs from v1: '+', '.join(mismatches))
    (a.out/'metadata.json').write_bytes(metadata)
    (a.out/'source.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in rows))
    comparison.update(scope='Current official bytes; release-time versions not certified.',source_jsonl_sha256=sha((a.out/'source.jsonl').read_bytes()),metadata_sha256=sha(metadata),roster_sha256=sha(a.roster.read_bytes()),source_audit_metadata_sha256=sha(a.audit_metadata.read_bytes()),producer_sha256=sha(Path(__file__).read_bytes()))
    (a.out/'source-audit.json').write_text(json.dumps(comparison,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'source_sha256':comparison['source_jsonl_sha256'],'metadata_sha256':comparison['metadata_sha256'],'audit_sha256':sha((a.out/'source-audit.json').read_bytes()),'body_mismatches':mismatches}))
if __name__=='__main__': main()
