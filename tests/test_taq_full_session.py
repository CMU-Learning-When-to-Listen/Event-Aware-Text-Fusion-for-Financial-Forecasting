import csv, importlib.util, io, sys, zipfile
from pathlib import Path
import pytest
scripts=Path(__file__).resolve().parents[1]/'scripts';sys.path.insert(0,str(scripts))
s=importlib.util.spec_from_file_location('full_audit',scripts/'audit_taq_full_session.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def test_replay_invalidates_and_inclusive_boundary_ties():
 r=m.Replay(0,30,10);r.update(2,True);r.update(10,True);r.update(10,False);r.update(20,True)
 duration,bounds=r.finish()
 assert duration=={'unknown':2,'valid':18,'invalid':10}
 assert bounds==[(None,None),(False,None),(True,0),(True,10)]
def test_window_counts_include_35_intervals_and_six_future():
 b=[(True,0)]*79
 assert m.window_counts(b)=={'candidate_windows':38,'endpoint_valid_windows':38,'endpoint_fresh_60s_windows':38}
 b[35]=(False,None)
 assert m.window_counts(b)['endpoint_valid_windows']==2
 b=[(True,0)]*79;b[35]=(True,60_000_000_001)
 assert m.window_counts(b)['endpoint_fresh_60s_windows']==2

def makezip(path,seqs):
 fields=m.FIELDS; stream=io.StringIO(newline='');w=csv.DictWriter(stream,fieldnames=fields);w.writeheader()
 for time,seq,cancel in seqs:
  r={k:'' for k in fields};r.update(DATE='2025-01-02',TIME_M=time,EX='P',BID='10',BIDSIZ='1',ASK='11',ASKSIZ='1',QU_COND='R',QU_SEQNUM=str(seq),NATBBO_IND='A',QU_CANCEL=cancel,QU_SOURCE='C',SYM_ROOT='SPY');w.writerow(r)
 with zipfile.ZipFile(path,'w') as z:z.writestr('input.csv',stream.getvalue())

def test_stream_chunk_crossing_and_tie(tmp_path):
 p=tmp_path/'a.zip';makezip(p,[('09:30:01.000000000',1,''),('09:35:00.000000000',2,''),('09:35:00.000000000',3,'B'),('09:40:00.000000000',4,'')])
 result=m.audit(p,chunk_size=1); replay=result['arca']
 assert replay['duration_ns']['unknown']==1_000_000_000
 assert replay['duration_ns']['invalid']==300_000_000_000
 assert replay['boundaries']['known_valid']==77
 assert result==m.audit(p,chunk_size=3)

def test_cross_chunk_sequence_rejected(tmp_path):
 p=tmp_path/'a.zip';makezip(p,[('09:30:01.000000000',2,''),('09:30:01.000000000',1,'')])
 with pytest.raises(ValueError,match='unordered'): m.audit(p,chunk_size=1)
