from datetime import datetime
from openpyxl import Workbook
from scripts.audit_usmpd_metadata import audit,SHEETS


def test_asset_values_are_not_required_and_meeting_dates_not_multiplied(tmp_path):
    w=Workbook();w.remove(w.active)
    for name in SHEETS:
        s=w.create_sheet(name);s.append(['Date','date_time','SP500'])
        s.append([datetime(2026,6,17),'14:00','not a parseable financial outcome'])
        s.append([datetime(2024,1,31),'14:00','another deliberately invalid outcome'])
    p=tmp_path/'dates-only.xlsx';w.save(p)
    r=audit(p)
    assert r['unique_dates_across_all_sheets']==2
    assert r['post_conservative_revision_date_unique_dates']==1
    assert r['financial_outcome_cells_extracted'] is False
    assert r['asset_nonmissing_coverage_checked'] is False
    assert all(s['rows']==2 for s in r['sheets'].values())
