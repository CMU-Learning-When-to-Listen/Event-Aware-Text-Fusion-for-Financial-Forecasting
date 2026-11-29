"""Inspect USMPD headers and event dates without reading financial outcomes."""
import argparse
import hashlib
import json
from pathlib import Path
from datetime import date,datetime
from openpyxl import load_workbook

SHEETS=('Statements','Press Conferences','Monetary Events','Minutes')


def audit(path):
    workbook=load_workbook(path,read_only=True,data_only=True)
    result={};all_dates=set()
    for name in SHEETS:
        sheet=workbook[name]
        header=[cell.value for cell in next(sheet.iter_rows(min_row=1,max_row=1))]
        if header[:2]!=['Date','date_time']:
            raise ValueError('Unexpected metadata-column layout')
        values=[]
        # Restrict extraction to the Date column; asset outcomes are never used.
        for row in sheet.iter_rows(min_row=2,min_col=1,max_col=1):
            v=row[0].value
            if v is None:continue
            if not isinstance(v,(date,datetime)):
                raise ValueError('Unexpected date cell type')
            values.append(v.date() if isinstance(v,datetime) else v)
        dates=set(values);all_dates.update(dates)
        result[name]=dict(rows=len(values),unique_dates=len(dates),first=min(dates).isoformat(),last=max(dates).isoformat(),
            columns=header,post_examined_old_price_support_dates=sum(d>date(2024,4,8) for d in dates),
            post_conservative_revision_date_dates=sum(d>=date(2026,4,21) for d in dates))
    workbook.close()
    return dict(source_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),sheets=result,
        unique_dates_across_all_sheets=len(all_dates),
        post_examined_old_price_support_unique_dates=sum(d>date(2024,4,8) for d in all_dates),
        post_conservative_revision_date_unique_dates=sum(d>=date(2026,4,21) for d in all_dates),
        financial_outcome_cells_extracted=False,asset_nonmissing_coverage_checked=False,text_eligibility_checked=False,
        current_post_decision_endpoint_parity=False,raw_35bar_history_available=False,
        caution='Date/header coverage is an upper bound, not a text or asset-eligibility count. Statement/conference/combined sheets repeat meeting dates. Revision-date scenario is conservative metadata, not a certified pretraining cutoff.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--xlsx',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();r=audit(a.xlsx);a.out.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:v for k,v in r.items() if k!='sheets'}))
