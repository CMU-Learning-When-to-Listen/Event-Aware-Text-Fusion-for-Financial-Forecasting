#!/usr/bin/env python3
"""Streaming one-session quote quality and Arca endpoint diagnostics; aggregate output only."""
import argparse, csv, hashlib, json, math, re, zipfile
from collections import Counter
from pathlib import Path
from audit_taq_quote_probe import FIELDS, ns

START=ns('09:30:00.000000000'); END=ns('16:00:00.000000000'); STEP=300_000_000_000
OPTIONAL={'BIDEX','ASKEX','NASDBBO_IND'}
def finite_positive(s):
    try:
        x=float(s); return math.isfinite(x) and x>0
    except (ValueError,TypeError): return False

def quote_valid(r):
    fields=('BID','ASK','BIDSIZ','ASKSIZ')
    return (r['QU_SOURCE']=='C' and r['QU_COND']=='R' and r['QU_CANCEL']=='' and
            all(finite_positive(r[k]) for k in fields) and float(r['BID'])<=float(r['ASK']))

class Replay:
    def __init__(self,start=START,end=END,step=STEP):
        if end<start or step<=0 or (end-start)%step: raise ValueError('invalid boundary grid')
        self.start,self.end,self.step=start,end,step
        self.cursor=start; self.next_boundary=start; self.state=None; self.last_update=None
        self.durations={'unknown':0,'valid':0,'invalid':0};self.boundaries=[]
    def _advance(self,t):
        self.durations['unknown' if self.state is None else ('valid' if self.state else 'invalid')]+=t-self.cursor
        self.cursor=t
    def _boundary(self):
        age=self.next_boundary-self.last_update if self.state is True else None
        self.boundaries.append((self.state,age))
        self.next_boundary+=self.step
    def update(self,t,is_valid):
        if t<self.cursor or t>self.end: raise ValueError('replay order or bounds')
        # Strict inequality preserves inclusive as-of semantics for ties.
        while self.next_boundary<t:
            self._advance(self.next_boundary);self._boundary()
        self._advance(t);self.state=bool(is_valid);self.last_update=t
    def finish(self):
        while self.next_boundary<=self.end:
            self._advance(self.next_boundary);self._boundary()
        return self.durations,self.boundaries

def window_counts(boundaries):
    # Anchor has 35 preceding intervals, hence 36 past endpoints including anchor,
    # plus six future endpoints: 42 endpoint states in each candidate window.
    valid=[v is True for v,age in boundaries];fresh=[v is True and age<=60_000_000_000 for v,age in boundaries]
    return {'candidate_windows':max(0,len(boundaries)-41),
            'endpoint_valid_windows':sum(all(valid[i-35:i+7]) for i in range(35,len(boundaries)-6)),
            'endpoint_fresh_60s_windows':sum(all(fresh[i-35:i+7]) for i in range(35,len(boundaries)-6))}

def hashfile(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def chunked_rows(reader, chunk_size):
    from itertools import islice
    if chunk_size<=0: raise ValueError('invalid chunk size')
    while True:
        batch=list(islice(reader,chunk_size))
        if not batch: return
        yield from batch

def audit(path, chunk_size=10000):
    replay=Replay(); counts={k:Counter() for k in ('EX','QU_COND','QU_CANCEL','QU_SOURCE','NATBBO_IND')}
    quality=Counter(); blanks=Counter(); rows=0; previous_t=None;previous_q=None; ties=0; div256=0; div1000=0; arca=0
    with zipfile.ZipFile(path) as z:
        names=[x for x in z.namelist() if x.lower().endswith('.csv')]
        if len(names)!=1: raise ValueError('expected one CSV')
        import io
        with z.open(names[0]) as raw, io.TextIOWrapper(raw,encoding='utf-8-sig',newline='') as stream:
            reader=csv.DictReader(stream); cols=reader.fieldnames
            if cols is None or len(cols)!=len(set(cols)) or not set(FIELDS)<=set(cols) or set(cols)-set(FIELDS)-OPTIONAL: raise ValueError('unexpected schema')
            for r in chunked_rows(reader,chunk_size):
                rows+=1
                if None in r or any(v is None for v in r.values()): raise ValueError('malformed CSV row')
                if r['DATE']!='2025-01-02' or r['SYM_ROOT']!='SPY' or r['SYM_SUFFIX']!='': raise ValueError('unexpected date or symbol')
                t=ns(r['TIME_M']); qstr=r['QU_SEQNUM']
                if not re.fullmatch(r'[0-9]+',qstr): raise ValueError('invalid sequence')
                q=int(qstr)
                if not START<=t<=END or (previous_t is not None and (t<previous_t or q<=previous_q)): raise ValueError('out of range or unordered')
                ties+=int(previous_t==t); previous_t,previous_q=t,q; div256+=int(t%256==0);div1000+=int(t%1000==0)
                for k,c in counts.items(): c[r[k] or '<blank>']+=1
                for k,v in r.items(): blanks[k]+=int(v=='')
                for k in ('BID','ASK','BIDSIZ','ASKSIZ'):
                    try:
                        x=float(r[k]); quality[k+'_missing_or_nonfinite']+=int(not math.isfinite(x));quality[k+'_nonpositive']+=int(math.isfinite(x) and x<=0)
                    except ValueError: quality[k+'_missing_or_nonfinite']+=1
                try:
                    b,a=float(r['BID']),float(r['ASK'])
                    if math.isfinite(b) and math.isfinite(a): quality['crossed']+=int(b>a);quality['locked']+=int(b==a)
                except ValueError: pass
                if r['EX']=='P': arca+=1;replay.update(t,quote_valid(r))
    if not rows: raise ValueError('empty CSV')
    durations,boundaries=replay.finish(); ages=sorted(age for state,age in boundaries if state is True); coverage={'count':len(boundaries),'unknown':sum(v is None for v,_ in boundaries),'known_invalid':sum(v is False for v,_ in boundaries),'known_valid':len(ages),'known_valid_age_le_60s':sum(age<=60_000_000_000 for age in ages),'valid_age_ns_min':ages[0] if ages else None,'valid_age_ns_median':ages[len(ages)//2] if ages else None,'valid_age_ns_max':ages[-1] if ages else None}
    return {'rows':rows,'schema':cols,'optional_requested_present':sorted(set(cols)&OPTIONAL),'optional_requested_missing':sorted(OPTIONAL-set(cols)),'counts':{k:dict(v) for k,v in counts.items()},'blank_field_counts':dict(blanks),'quality':dict(quality),'clock':{'equal_time_adjacent':ties,'fractional_ns_divisible_256':div256,'fractional_ns_divisible_1000':div1000},'arca':{'updates':arca,'duration_ns':durations,'boundaries':coverage,'windows':window_counts(boundaries)},'intervals':(END-START)//STEP}

def main():
    p=argparse.ArgumentParser();p.add_argument('private_zip',type=Path);p.add_argument('output',type=Path);p.add_argument('--chunk-size',type=int,default=10000);a=p.parse_args()
    if a.output.exists(): raise SystemExit('output exists; refusing overwrite')
    archive_hash=hashfile(a.private_zip); result=audit(a.private_zip,a.chunk_size); a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    (a.output/'provenance.json').write_text(json.dumps({'archive_sha256':archive_hash,'script_sha256':hashfile(Path(__file__)),'shared_probe_script_sha256':hashfile(Path(__file__).with_name('audit_taq_quote_probe.py')),'protocol_sha256':hashfile(Path(__file__).resolve().parents[1]/'docs'/'TAQ_FULL_SESSION_QUALITY_PROTOCOL.md'),'scope':'single session source and endpoint diagnostic; not NBBO or predictive evaluation'},indent=2)+'\n')
if __name__=='__main__':main()
