"""Inspect USMPD headers and event dates without reading financial outcomes."""
import argparse
import hashlib
import json
from pathlib import Path
from datetime import date,datetime
import posixpath
import zipfile
import xml.etree.ElementTree as ET
from openpyxl.utils.datetime import from_excel,WINDOWS_EPOCH,MAC_EPOCH

SHEETS=('Statements','Press Conferences','Monetary Events','Minutes')


def audit(path):
    ns='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
    rid='{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'
    result={};all_dates=set()
    # Generic workbook readers may convert every numeric cell before selecting
    # columns. XML extraction below converts only columnA date values.
    with zipfile.ZipFile(path) as archive:
        book=ET.fromstring(archive.read('xl/workbook.xml'))
        prop=book.find(ns+'workbookPr')
        epoch=MAC_EPOCH if prop is not None and prop.get('date1904') in ('1','true') else WINDOWS_EPOCH
        rel={r.get('Id'):r.get('Target') for r in ET.fromstring(archive.read('xl/_rels/workbook.xml.rels'))}
        sheets={s.get('name'):rel[s.get(rid)] for s in book.find(ns+'sheets')}
        strings=[]
        if 'xl/sharedStrings.xml' in archive.namelist():
            strings=[''.join(t.text or '' for t in si.iter(ns+'t')) for si in ET.fromstring(archive.read('xl/sharedStrings.xml'))]
        def text(cell):
            if cell.get('t')=='inlineStr':return ''.join(t.text or '' for t in cell.iter(ns+'t'))
            v=cell.find(ns+'v')
            if v is None:return None
            return strings[int(v.text)] if cell.get('t')=='s' else v.text
        for name in SHEETS:
            target=sheets[name]
            file=target.lstrip('/') if target.startswith('/') else posixpath.normpath(posixpath.join('xl',target))
            values=[];header=[]
            with archive.open(file) as stream:
                for _,row in ET.iterparse(stream,events=('end',)):
                    if row.tag!=ns+'row':continue
                    cells=list(row)
                    if row.get('r')=='1':
                        header=[text(c) for c in cells]
                        if header[:2]!=['Date','date_time']:raise ValueError('Unexpected metadata-column layout')
                    else:
                        column_a=next((c for c in cells if c.get('r')=='A'+row.get('r')),None)
                        if column_a is not None:
                            value=text(column_a)
                            if value is not None:
                                v=(datetime.fromisoformat(value) if column_a.get('t') in ('d','s','inlineStr')
                                   else from_excel(float(value),epoch))
                                if not isinstance(v,(date,datetime)):raise ValueError('Unexpected date cell type')
                                values.append(v.date() if isinstance(v,datetime) else v)
                    row.clear()
            dates=set(values);all_dates.update(dates)
            result[name]=dict(rows=len(values),unique_dates=len(dates),first=min(dates).isoformat(),last=max(dates).isoformat(),
                columns=header,post_examined_old_price_support_dates=sum(d>date(2024,4,8) for d in dates),
                post_conservative_revision_date_dates=sum(d>=date(2026,4,21) for d in dates))
    return dict(source_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),sheets=result,
        unique_dates_across_all_sheets=len(all_dates),
        post_examined_old_price_support_unique_dates=sum(d>date(2024,4,8) for d in all_dates),
        post_conservative_revision_date_unique_dates=sum(d>=date(2026,4,21) for d in all_dates),
        financial_outcome_cells_extracted=False,asset_nonmissing_coverage_checked=False,text_eligibility_checked=False,
        financial_outcome_cells_converted_to_numbers=False,
        current_post_decision_endpoint_parity=False,raw_35bar_history_available=False,
        caution='Date/header coverage is an upper bound, not a text or asset-eligibility count. Statement/conference/combined sheets repeat meeting dates. Revision-date scenario is conservative metadata, not a certified pretraining cutoff.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--xlsx',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();r=audit(a.xlsx);a.out.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:v for k,v in r.items() if k!='sheets'}))
