#!/usr/bin/env python3
"""Bounded official-source retrieval, with private content-addressed snapshots."""
import argparse, csv, datetime as dt, hashlib, json, re, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse
from bs4 import BeautifulSoup

EXPECTED='664d17bd456eec49fff8fbe5b38dd600e1b7aef3099a8b718e4ce8656778cc0c'
MONTHS='January February March April May June July August September October November December'
DATE=r'(?:'+ '|'.join(MONTHS.split())+r')\s+\d{1,2},\s+\d{4}'
def parse_date(s):
    try: return dt.datetime.strptime(re.sub(r'\s+',' ',s.strip()),'%B %d, %Y').date().isoformat()
    except ValueError: return ''
def release_evidence(html, kind):
    soup=BeautifulSoup(html,'html.parser')
    # Require expected source structure, not just an HTTP 200 response.
    if kind=='fomc_statement':
        if not soup.title or 'Federal Reserve issues FOMC statement' not in soup.title.get_text(' ',strip=True): return '', ''
        date=soup.select_one('p.article__time'); release=soup.select_one('p.releaseTime')
        ds=parse_date(date.get_text(' ',strip=True)) if date else ''
        match=re.search(r'For release at\s+(\d{1,2}:\d{2})\s*p\.?m\.?\s*(EST|EDT|ET)',release.get_text(' ',strip=True),re.I) if release else None
        tm=match.group(1)+' p.m. '+match.group(2).upper() if match else ''
        return ds,tm
    # Minutes page must explicitly label a release date; meeting heading is not one.
    article=soup.select_one('#article')
    if not article or 'Minutes of the Federal Open Market Committee' not in article.get_text(' ',strip=True): return '', ''
    text=article.get_text(' ',strip=True)
    match=re.search(r'(?:Released|Release Date:)\s+('+DATE+r')(?:\s+(?:at\s+)?(\d{1,2}:\d{2})\s*p\.?m\.?\s*(EST|EDT|ET)?)?',text,re.I)
    if not match: return '',''
    return parse_date(match.group(1)), (match.group(2)+' p.m. '+(match.group(3) or 'ET').upper()) if match.group(2) else ''
class OfficialRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        if urlparse(newurl).hostname!='www.federalreserve.gov': raise ValueError('off-domain redirect')
        return super().redirect_request(req,fp,code,msg,headers,newurl)
def fetch(row, snapshot):
    url=row['source_url']; result={'type':row['type'],'planned_release_date':row['release_date'],'source_url':url,'status':'unknown','source_sha256':'','official_body_release_date':'','official_body_release_time':'','body_date_matches_planned':'','evidence_grade':'unknown'}
    try:
        if urlparse(url).scheme!='https' or urlparse(url).hostname!='www.federalreserve.gov': raise ValueError('unexpected URL')
        opener=urllib.request.build_opener(OfficialRedirect())
        req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0 (compatible; research source audit)'})
        with opener.open(req,timeout=20) as response:
            data=response.read(); status=response.status; content_type=response.headers.get_content_type()
        digest=hashlib.sha256(data).hexdigest(); (snapshot/digest).write_bytes(data)
        result.update(status=str(status),source_sha256=digest)
        if status==200 and content_type=='text/html':
            date,time=release_evidence(data,row['type']); result.update(official_body_release_date=date,official_body_release_time=time,body_date_matches_planned=str(date==row['release_date']).lower() if date else '',evidence_grade='dated_official_body_time' if date and time else ('dated_official_body' if date else 'current_official_bytes_only'))
        else: result['status']=str(status)+':unexpected_content_type:'+content_type
    except urllib.error.HTTPError as e: result['status']='HTTP '+str(e.code)
    except Exception as e: result['status']=type(e).__name__+': '+str(e)[:160]
    return result
def minutes_release_evidence(html):
    """Return explicit body date, time, and unique linked meeting URL, or unknown."""
    from urllib.parse import urljoin, urlparse
    soup=BeautifulSoup(html,'html.parser')
    if not soup.title or 'Minutes of the Federal Open Market Committee' not in soup.title.get_text(' ',strip=True): return '', '', ''
    date=soup.select_one('p.article__time'); release=soup.select_one('p.releaseTime')
    ds=parse_date(date.get_text(' ',strip=True)) if date else ''
    match=re.search(r'For release at\s+(\d{1,2}:\d{2})\s*p\.?m\.?\s*(EST|EDT|ET)',release.get_text(' ',strip=True),re.I) if release else None
    tm=match.group(1)+' p.m. '+match.group(2).upper() if match else ''
    links=set()
    for a in soup.select('a[href]'):
        u=urljoin('https://www.federalreserve.gov',a['href']); parsed=urlparse(u)
        if parsed.scheme=='https' and parsed.hostname=='www.federalreserve.gov' and re.fullmatch(r'/monetarypolicy/fomcminutes\d{8}\.htm',parsed.path) and not parsed.query and not parsed.fragment: links.add(u)
    return ds,tm,next(iter(links)) if len(links)==1 else ''

def match_minutes(meeting_url, candidates):
    matches=[r for r in candidates if r['type']=='fomc_minutes' and r['source_url']==meeting_url]
    return matches[0] if meeting_url and len(matches)==1 else None

def main():
    ap=argparse.ArgumentParser();ap.add_argument('input',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args()
    raw=a.input.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=EXPECTED: raise SystemExit('input hash mismatch')
    rows=list(csv.DictReader(raw.decode('utf-8-sig').splitlines()))
    if len(rows)!=53: raise SystemExit('unexpected row count')
    rows=[r for r in rows if r['type'] in ('fomc_statement','fomc_minutes')]
    if len(rows)!=31: raise SystemExit('unexpected FOMC count')
    a.output.mkdir(parents=True,exist_ok=False); snapshot=a.output/'snapshots'; snapshot.mkdir()
    with ThreadPoolExecutor(max_workers=2) as pool: results=list(pool.map(lambda r:fetch(r,snapshot),rows))
    with (a.output/'metadata.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=results[0].keys());w.writeheader();w.writerows(results)
    print(json.dumps({'rows':len(results),'status_counts':{s:sum(r['status']==s for r in results) for s in sorted({r['status'] for r in results})}}))
if __name__=='__main__': main()
