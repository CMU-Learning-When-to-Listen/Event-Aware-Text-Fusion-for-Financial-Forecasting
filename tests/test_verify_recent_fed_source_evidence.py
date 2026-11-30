import hashlib, importlib.util, sys
from pathlib import Path
import pytest
scripts=Path(__file__).resolve().parents[1]/'scripts';sys.path.insert(0,str(scripts))
s=importlib.util.spec_from_file_location('verify_fed',scripts/'verify_recent_fed_source_evidence.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def test_rejects_hash_mismatch(tmp_path):
 digest='0'*64; (tmp_path/digest).write_bytes(b'wrong')
 with pytest.raises(ValueError,match='SHA-256 mismatch'): m.snapshot(digest,[tmp_path])
def test_rejects_wrong_meeting_link(tmp_path):
 body=b'<title>Minutes of the Federal Open Market Committee</title><p class="article__time">January 8, 2025</p><p class="releaseTime">For release at 2:00 p.m. EST</p><a href="/monetarypolicy/fomcminutes20241218.htm">HTML</a>'
 digest=hashlib.sha256(body).hexdigest();(tmp_path/digest).write_bytes(body)
 row={'status':'200','source_sha256':digest,'release_evidence_sha256':digest,'type':'fomc_minutes','source_url':'https://www.federalreserve.gov/monetarypolicy/fomcminutes20241219.htm','mapping_status':'matched'}
 with pytest.raises(ValueError,match='meeting link mismatch'): m.verify_row(row,[tmp_path])
