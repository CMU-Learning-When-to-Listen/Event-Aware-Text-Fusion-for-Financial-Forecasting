#!/usr/bin/env python3
"""Offline Federal Reserve article audit; optional bounded current-PDF and CDX probes."""
import argparse, collections, csv, difflib, gzip, hashlib, json, re, subprocess, tempfile, urllib.request, urllib.parse
from pathlib import Path
from bs4 import BeautifulSoup

WORD = re.compile(r"[\w]+(?:[-’'][\w]+)*", re.UNICODE)
NUMBER = re.compile(r'\d+(?:[.,]\d+)?(?:-\d+/\d+)?')
PERCENT = re.compile(r'\b\d+(?:[.,]\d+)?(?:-\d+/\d+)?\s*(?:percent|%)', re.I)
DATE = re.compile(r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b', re.I)
def sha(b): return hashlib.sha256(b).hexdigest()
def norm(s): return ' '.join(WORD.findall(s.lower()))
def extract(data, typ):
    soup=BeautifulSoup(data,'html.parser'); article=soup.select_one('#article')
    if article is None: raise ValueError('missing article')
    pdf=[urllib.parse.urljoin('https://www.federalreserve.gov',a['href']) for a in soup.select('a[href]') if '.pdf' in a['href'].lower()]
    if typ=='fomc_statement':
        bodies=[d for d in article.select('div.col-xs-12.col-sm-8.col-md-8') if d.find('p') and 'heading' not in d.get('class',[])]
        if len(bodies)!=1: raise ValueError('ambiguous statement body')
        container=bodies[0]; ps=[p.get_text(' ',strip=True) for p in container.find_all('p')]
        excluded=[p for p in ps if re.search(r'^For media inquiries|^Implementation Note',p,re.I)]
        ps=[p for p in ps if p not in excluded]
        implementation=any('implementation note' in a.get_text(' ',strip=True).lower() for a in container.select('a[href]'))
    else:
        ps=[p.get_text(' ',strip=True) for p in article.find_all('p')];ps=[p for p in ps if p and not re.fullmatch(r'(PDF|HTML)',p,re.I)]; implementation=False
    return ps,pdf,implementation

def policy(ps):
    candidates=[p for p in ps if re.search(r'target range for the federal funds rate',p,re.I) and re.search(r'\b(?:maintain|raise|increase|lower|reduce)\b',p,re.I)]
    if not candidates:return {'direction':'unknown','target_range':'unknown','basis_points':'unknown'},''
    p=candidates[0]; m=re.search(r'\b(maintain|raise|increase|lower|reduce)\b.{0,100}?target range for the federal funds rate(?:\s+by\s+[\d/]+\s+percentage\s+points?)?\s+(?:at|to)\s+([\d\s/–‑-]+?\s+to\s+[\d\s/–‑-]+?)\s+percent',p,re.I)
    bp=re.findall(r'\b\d+(?:\.\d+)?\s+basis points?\b',p,re.I)
    return {'direction':m.group(1).lower() if m else 'unknown','target_range':'found' if m else 'unknown','basis_points':'found' if bp else 'not_explicit'},p

def compare_pdf(html, pdf_text, typ):
    """Match the audited HTML paragraphs against PDF text; preserve original metric definitions."""
    hnum=collections.Counter(NUMBER.findall(html)); pnum=collections.Counter(NUMBER.findall(pdf_text))
    result={'normalized_word_similarity':round(difflib.SequenceMatcher(None,norm(html).split(),norm(pdf_text).split(),autojunk=False).ratio(),4),
        'html_number_occurrences':sum(hnum.values()), 'html_number_occurrences_in_pdf':sum((hnum&pnum).values()), 'pdf_number_occurrences':sum(pnum.values())}
    if typ=='fomc_statement':
        first=pdf_text.split('\f')[0]
        result.update({'scope_note':'Statement PDF includes implementation note after first page',
            'first_page_normalized_word_similarity':round(difflib.SequenceMatcher(None,norm(html).split(),norm(first).split(),autojunk=False).ratio(),4),
            'first_page_html_number_occurrences_in_pdf':sum((hnum&collections.Counter(NUMBER.findall(first))).values())})
    else:
        result['scope_note']='Minutes PDF includes pagination and formatting differences; separate SEP not included'
    return result

def compare_archive(row, response, raw, current, release):
    """Recheck one offline Memento and matching official release body from retained bytes."""
    if sha(raw)!=response['sha256'] or sha(current)!=row['source_sha256'] or sha(release)!=row['release_evidence_sha256']:
        raise ValueError('archive or official snapshot hash mismatch')
    body=gzip.decompress(raw) if raw.startswith(b'\x1f\x8b') else raw
    page=BeautifulSoup(body,'html.parser'); article=page.select_one('#article'); headers={k.lower():v for k,v in response['headers'].items()}
    press=BeautifulSoup(release,'html.parser').select_one('#article'); text=press.get_text(' ',strip=True) if press else ''
    source=row['source_url']; original=f'<{source}>; rel="original"' in headers.get('link','')
    title=bool(page.title and page.title.get_text(' ',strip=True)=='The Fed - Monetary Policy:')
    meeting=bool(article and 'Minutes of the Federal Open Market Committee December 17–18, 2024' in article.get_text(' ',strip=True))
    press_ok=bool(re.search(r'January\s+0?8,\s+2025',text) and 'For release at 2:00 p.m. EST' in text and any(x.get('href','').endswith('/monetarypolicy/fomcminutes20241218.htm') for x in press.select('a[href]')))
    if not (original and title and meeting and press_ok and headers.get('memento-datetime')=='Wed, 08 Jan 2025 19:10:08 GMT' and response['status']==200):
        raise ValueError('capture identity or release verification failed')
    old,_,_=extract(body,'fomc_minutes'); new,_,_=extract(current,'fomc_minutes'); oldn=[norm(x) for x in old];newn=[norm(x) for x in new]
    oldnums=collections.Counter(NUMBER.findall(' '.join(old)));newnums=collections.Counter(NUMBER.findall(' '.join(new)))
    return {'source_url':source,'capture_timestamp_utc':'2025-01-08T19:10:08Z','official_release_time':'2025-01-08T19:00:00Z','seconds_after_release':608,'capture_response_sha256':sha(raw),'decoded_html_sha256':sha(body),'current_html_sha256':sha(current),'release_evidence_sha256':sha(release),'response_status':response['status'],'original_url_verified_from_memento_link':original,'title_verified':title,'meeting_heading_verified':meeting,'release_press_date_time_and_minutes_link_verified':press_ok,'capture_paragraphs':len(old),'current_paragraphs':len(new),'normalized_paragraph_sequence_equal':oldn==newn,'exact_normalized_paragraph_multiset_intersection':sum((collections.Counter(oldn)&collections.Counter(newn)).values()),'capture_numeric_occurrences':sum(oldnums.values()),'current_numeric_occurrences':sum(newnums.values()),'numeric_multisets_equal':oldnums==newnums,'numeric_multiset_intersection':sum((oldnums&newnums).values()),'limitation':'Capture is after release; it does not establish first-public bytes or availability before a five-minute decision.'}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--metadata',required=True);ap.add_argument('--snapshots',required=True);ap.add_argument('--out',required=True);ap.add_argument('--private',required=True);ap.add_argument('--fetch',action='store_true');ap.add_argument('--pdf-manifest',help='prior comparison JSON with selected PDF hashes');ap.add_argument('--pdf-snapshots',help='content-addressed PDF directory for offline comparison');ap.add_argument('--archive-response');ap.add_argument('--archive-bytes');ap.add_argument('--archive-release');a=ap.parse_args()
    archive_inputs=[a.archive_response,a.archive_bytes,a.archive_release]
    if any(archive_inputs) and not all(archive_inputs): ap.error('provide all three archive inputs')
    if a.fetch and any(archive_inputs): ap.error('archive comparison is offline only')
    if a.fetch and (a.pdf_manifest or a.pdf_snapshots): ap.error('--fetch and offline PDF inputs are mutually exclusive')
    if bool(a.pdf_manifest) != bool(a.pdf_snapshots): ap.error('provide both --pdf-manifest and --pdf-snapshots')
    out=Path(a.out);priv=Path(a.private)
    if out.exists() or priv.exists(): raise FileExistsError('output and private directories must both be new')
    out.mkdir(parents=True,exist_ok=False);priv.mkdir(parents=True,exist_ok=False)
    rows=list(csv.DictReader(open(a.metadata)));results=[];prev={};texts={};excerpts={};pdfs={}
    for r in sorted(rows,key=lambda x:(x['type'],x['planned_release_date'])):
        data=(Path(a.snapshots)/r['source_sha256']).read_bytes()
        if sha(data)!=r['source_sha256']:raise ValueError('snapshot hash mismatch')
        ps,links,impl=extract(data,r['type']); text=' '.join(ps); nps=[norm(p) for p in ps if norm(p)]; counts=collections.Counter(nps); prior=set(prev.get(r['type'],[])); shared=sum(1 for p in nps if p in prior)
        info,excerpt=policy(ps) if r['type']=='fomc_statement' else ({},''); key=r['type']+'_'+r['planned_release_date'];texts[key]=text;excerpts[key]=excerpt;pdfs[key]=links
        results.append({'type':r['type'],'date':r['planned_release_date'],'source_url':r['source_url'],'source_sha256':r['source_sha256'],'paragraphs':len(ps),'words':len(WORD.findall(text)),'numbers':len(NUMBER.findall(text)),'percent_expressions':len(PERCENT.findall(text)),'dates':len(DATE.findall(text)),'duplicate_paragraphs':sum(v-1 for v in counts.values()),'previous_shared_paragraphs':shared,'previous_shared_fraction':round(shared/len(nps),4) if nps and prior else None,'implementation_note_link':impl,'pdf_links':links,**info});prev[r['type']]=nps
    statements=[x for x in results if x['type']=='fomc_statement']; sample=[statements[i] for i in (0,len(statements)//2,len(statements)-1)]
    (priv/'manual_review.json').write_text(json.dumps({x['date']:excerpts[x['type']+'_'+x['date']] for x in sample},indent=2))
    selected=[]
    for typ in ('fomc_statement','fomc_minutes'):
        group=[x for x in results if x['type']==typ];selected.extend([group[0],group[-1]])
    comparisons=[];archive={'attempted':False,'release_day_certified':0}
    manifest=json.loads(Path(a.pdf_manifest).read_text()) if a.pdf_manifest else []
    if a.fetch or manifest:
        for x in selected:
            key=x['type']+'_'+x['date']; urls=pdfs[key]
            if not urls: raise ValueError('selected page has no observed PDF link')
            if a.fetch:
                c={'type':x['type'],'date':x['date'],'url':urls[0]}
                with urllib.request.urlopen(urllib.request.Request(urls[0],headers={'User-Agent':'research-audit/1.0'}),timeout=15) as f:
                    b=f.read(10000001); c['status']=f.status;c['last_modified']=f.headers.get('Last-Modified')
                if len(b)>10000000: raise ValueError('PDF exceeds limit')
                h=sha(b);c['pdf_sha256']=h; dest=priv/'pdf-snapshots'/h;dest.parent.mkdir(exist_ok=True)
                if not dest.exists(): dest.write_bytes(b)
            else:
                matches=[z for z in manifest if z['type']==x['type'] and z['date']==x['date']]
                if len(matches)!=1 or matches[0]['url']!=urls[0]: raise ValueError('manifest does not match selected observed PDF')
                saved=matches[0]; h=saved['pdf_sha256']; dest=Path(a.pdf_snapshots)/h
                if sha(dest.read_bytes())!=h: raise ValueError('PDF snapshot hash mismatch')
                c={k:saved[k] for k in ('type','date','url','status','last_modified','pdf_sha256') if k in saved}
            p=subprocess.run(['pdftotext','-layout',str(dest),'-'],capture_output=True,check=True).stdout.decode('utf8','replace')
            c.update(compare_pdf(texts[key],p,x['type']));comparisons.append(c)
        if len(manifest) not in (0, len(selected)): raise ValueError('unexpected PDF manifest entries')
    if a.fetch:
        try:
            url='https://web.archive.org/cdx/search/cdx?'+urllib.parse.urlencode({'url':rows[0]['source_url'],'output':'json','filter':'statuscode:200','limit':'5'})
            with urllib.request.urlopen(url,timeout=15) as f: archive={'attempted':True,'status':f.status,'metadata':json.loads(f.read(100000).decode()),'release_day_certified':0,'note':'capture metadata only; content not verified'}
        except Exception as e:archive={'attempted':True,'error':str(e)[:250],'release_day_certified':0,'note':'stopped archive route after first failure'}
    archive_comparison=None
    if all(archive_inputs):
        source='https://www.federalreserve.gov/monetarypolicy/fomcminutes20241218.htm'
        matches=[r for r in rows if r['source_url']==source]
        if len(matches)!=1: raise ValueError('archive source missing or duplicated')
        row=matches[0]; archive_comparison=compare_archive(row,json.loads(Path(a.archive_response).read_text()),Path(a.archive_bytes).read_bytes(),(Path(a.snapshots)/row['source_sha256']).read_bytes(),Path(a.archive_release).read_bytes())
        (out/'archive-capture-comparison.json').write_text(json.dumps(archive_comparison,indent=2)+'\n')
    (out/'row-metrics.json').write_text(json.dumps(results,indent=2)+'\n');(out/'pdf-comparisons.json').write_text(json.dumps(comparisons,indent=2)+'\n');(out/'archive.json').write_text(json.dumps(archive,indent=2)+'\n')
    counts=collections.Counter((x.get('direction','unknown'),x.get('target_range','unknown'),x.get('basis_points','unknown')) for x in statements)
    metrics={'rows':len(results),'statements':len(statements),'minutes':len(results)-len(statements),'statement_policy_extraction':{str(k):v for k,v in counts.items()},'implementation_note_links':sum(x['implementation_note_link'] for x in statements),'initial_release_day_archive_certified':0,'verified_same_day_archive_captures':int(archive_comparison is not None),'verified_release_time_or_5min_versions':0,'pdf_comparisons':len(comparisons)}
    # Cross-format similarity is not evidence of identical document scope.
    metrics['pdf_same_scope_proven'] = 0
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n');print(json.dumps(metrics,indent=2))
if __name__=='__main__':main()
