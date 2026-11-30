import importlib.util
from pathlib import Path
p=Path(__file__).resolve().parents[1]/'scripts'/'audit_recent_fed_sources.py'
s=importlib.util.spec_from_file_location('fed_audit',p); m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def test_press_date_and_time():
    h='<title>Federal Reserve issues FOMC statement</title><p class="article__time">January 29, 2025</p><p class="releaseTime">For release at 2:00 p.m. EST</p>'
    assert m.release_evidence(h,'fomc_statement') == ('2025-01-29','2:00 p.m. EST')
def test_minutes_meeting_date_is_not_release_date():
    h='<div id="article"><h3>Minutes of the Federal Open Market Committee</h3><p>December 17–18, 2024</p></div>'
    assert m.release_evidence(h,'fomc_minutes') == ('','')
    assert m.parse_date('January 8, 2025')=='2025-01-08'
def test_invalid_page_cannot_certify_release():
    h='<title>Access denied</title><p class="article__time">January 8, 2025</p><p class="releaseTime">For release at 2:00 p.m. EST</p>'
    assert m.release_evidence(h,'fomc_statement') == ('','')

def test_cross_year_release_maps_exact_meeting_link():
 h='<title>Minutes of the Federal Open Market Committee</title><p class="article__time">January 8, 2025</p><p class="releaseTime">For release at 2:00 p.m. EST</p><a href="/monetarypolicy/fomcminutes20241218.htm">HTML</a>'
 date,time,url=m.minutes_release_evidence(h)
 assert (date,time)==('2025-01-08','2:00 p.m. EST')
 assert m.match_minutes(url,[{'type':'fomc_minutes','source_url':url,'release_date':'2025-01-08'}])['release_date']=='2025-01-08'
 assert m.match_minutes(url,[{'type':'fomc_minutes','source_url':url.replace('18','19'),'release_date':'2025-01-08'}]) is None
 assert m.match_minutes(url,[{'type':'fomc_minutes','source_url':url}]*2) is None
