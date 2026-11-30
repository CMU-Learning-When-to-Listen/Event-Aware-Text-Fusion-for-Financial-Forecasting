#!/usr/bin/env python3
"""Aggregate-only audit of a private Daily TAQ quote ZIP; no event output."""
import argparse, hashlib, json, re, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

FIELDS='DATE TIME_M EX BID BIDSIZ ASK ASKSIZ QU_COND QU_SEQNUM NATBBO_IND QU_CANCEL QU_SOURCE SYM_ROOT SYM_SUFFIX'.split()
def ns(s):
    m=re.fullmatch(r'(\d{1,2}):(\d{2}):(\d{2})\.(\d{1,9})',s)
    if not m: raise ValueError('invalid time')
    h,mi,se=map(int,m.group(1,2,3))
    if h>23 or mi>59 or se>59: raise ValueError('invalid time')
    return ((h*60+mi)*60+se)*10**9+int(m.group(4).ljust(9,'0'))
def valid(r):
    # Conservative two-sided regular CTA quote; every other event invalidates.
    try:
        b,a,bs,ass=map(float,(r.BID,r.ASK,r.BIDSIZ,r.ASKSIZ))
        return r.QU_SOURCE=='C' and r.QU_COND=='R' and r.QU_CANCEL=='' and all(np.isfinite([b,a,bs,ass])) and b>0 and a>0 and bs>0 and ass>0 and b<=a
    except (ValueError, TypeError): return False

def state_duration(events, start, end):
    """Events are (time_ns, sequence, valid), ordered; invalid replaces state."""
    if start > end: raise ValueError('invalid interval')
    unknown, good, bad = 0, 0, 0
    cursor, state, previous = start, None, None
    for t, sequence, is_valid in events:
        if not start <= t <= end: raise ValueError('event outside interval')
        if previous is not None and (t < previous[0] or sequence <= previous[1]):
            raise ValueError('event time or sequence out of order')
        duration = t - cursor
        if state is None: unknown += duration
        elif state: good += duration
        else: bad += duration
        cursor, state, previous = t, bool(is_valid), (t, sequence)
    duration = end - cursor
    if state is None: unknown += duration
    elif state: good += duration
    else: bad += duration
    return unknown, good, bad

def audit(path):
    with zipfile.ZipFile(path) as z:
        names=[x for x in z.namelist() if x.lower().endswith('.csv')]
        if len(names)!=1: raise ValueError('expected exactly one CSV')
        with z.open(names[0]) as f: d=pd.read_csv(f,dtype=str,keep_default_na=False)
    if list(d.columns)!=FIELDS: raise ValueError('unexpected schema')
    t=d.TIME_M.map(ns); q=d.QU_SEQNUM.map(lambda x: int(x) if re.fullmatch(r'[0-9]+', x) else (_ for _ in ()).throw(ValueError('invalid sequence'))); start=ns('09:30:00.000000000'); end=ns('09:35:00.000000000')
    if d.empty or not ((d.DATE=='2025-01-02') & (d.SYM_ROOT=='SPY') & (d.SYM_SUFFIX=='')).all(): raise ValueError('unexpected date or symbol')
    if ((t<start)|(t>end)).any(): raise ValueError('timestamp outside requested interval')
    if (t.diff().dropna()<0).any() or (q.diff().dropna()<=0).any(): raise ValueError('time or sequence out of order')
    nums={c:pd.to_numeric(d[c],errors='coerce') for c in ['BID','ASK','BIDSIZ','ASKSIZ']}
    dt=t.diff(); dq=q.diff(); p=d[d.EX=='P']; pt=t.loc[p.index]; ok=p.apply(valid,axis=1)
    # Time-weighted state, each update (including invalid) replaces prior state.
    # Unknown before first message. Simultaneous messages are processed in input order.
    unknown, good, bad = state_duration(zip(pt, q.loc[p.index], ok), start, end)
    def counts(c): return {str(k) if k else '<blank>':int(v) for k,v in d[c].value_counts().items()}
    return {'rows':len(d),'columns':FIELDS,'date_counts':counts('DATE'),'root_counts':counts('SYM_ROOT'),'suffix_counts':counts('SYM_SUFFIX'),'exchange_counts':counts('EX'),'condition_counts':counts('QU_COND'),'cancel_counts':counts('QU_CANCEL'),'source_counts':counts('QU_SOURCE'),'national_bbo_indicator_counts':counts('NATBBO_IND'), 'clock':{'min_ns_of_day':int(t.min()),'max_ns_of_day':int(t.max()),'outside_requested_inclusive':int(((t<start)|(t>end)).sum()),'timestamp_decreases':int((dt<0).sum()),'same_timestamp_adjacent':int((dt==0).sum()),'sequence_decreases_adjacent':int((dq<0).sum()),'duplicate_sequence_rows':int(q.duplicated().sum()),'duplicate_time_sequence_rows':int(pd.DataFrame({'t':t,'q':q}).duplicated().sum()),'same_time_sequence_decreases':int(((dt==0)&(dq<0)).sum()),'fractional_ns_divisible_by_1000':int(((t%1000)==0).sum()),'fractional_ns_divisible_by_256':int(((t%256)==0).sum())},'quality':{'missing_or_nonnumeric':{c:int(v.isna().sum()) for c,v in nums.items()},'nonpositive':{c:int((v<=0).sum()) for c,v in nums.items()},'crossed':int((nums['BID']>nums['ASK']).sum()),'locked':int((nums['BID']==nums['ASK']).sum())},'arca_replay':{'rows':len(p),'valid_updates':int(ok.sum()),'invalidating_updates':int((~ok).sum()),'initial_unknown_ns':unknown,'valid_state_ns':good,'invalid_state_ns':bad,'interval_ns':end-start}}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('private_zip',type=Path); ap.add_argument('out',type=Path); a=ap.parse_args()
    if a.out.exists(): raise SystemExit('output exists; refusing overwrite')
    m=audit(a.private_zip); a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'metrics.json').write_text(json.dumps(m,indent=2)+'\n')
if __name__=='__main__': main()
