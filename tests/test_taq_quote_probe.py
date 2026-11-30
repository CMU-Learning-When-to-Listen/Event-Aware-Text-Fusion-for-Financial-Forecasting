import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest
p=Path(__file__).resolve().parents[1]/'scripts'/'audit_taq_quote_probe.py'
s=importlib.util.spec_from_file_location('quote_audit',p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
def row(**kw):
 d=dict(BID='10',ASK='11',BIDSIZ='1',ASKSIZ='2',QU_SOURCE='C',QU_COND='R',QU_CANCEL=''); d.update(kw); return SimpleNamespace(**d)
def test_integer_clock():
 assert m.ns('9:30:00.000794368') == 34200000794368
 with pytest.raises(ValueError): m.ns('09:30:61.0')
def test_invalid_update():
 assert [m.valid(r) for r in [row(),row(QU_CANCEL='B'),row(QU_COND='N'),row(BID='12'),row()]] == [True,False,False,False,True]
def test_missing_and_nonfinite_invalid():
 assert not m.valid(row(BID=''))
 assert not m.valid(row(ASK='nan'))

def test_state_replacement_and_same_timestamp_order():
    events=[(2,1,m.valid(row())),(4,2,m.valid(row(QU_CANCEL='B'))),
            (4,3,m.valid(row(QU_COND='N'))),(7,4,m.valid(row()))]
    assert m.state_duration(events,0,10)==(2,5,3)
    # At a shared timestamp the later sequence wins without elapsed time.
    assert m.state_duration([(1,1,True),(1,2,False)],0,3)==(1,0,2)
    assert m.state_duration([(1,1,False),(1,2,True)],0,3)==(1,2,0)

def test_state_rejects_invalid_order_and_bounds():
    with pytest.raises(ValueError): m.state_duration([(2,2,True),(2,1,False)],0,3)
    with pytest.raises(ValueError): m.state_duration([(2,1,True),(1,2,False)],0,3)
    with pytest.raises(ValueError): m.state_duration([(4,1,True)],0,3)
