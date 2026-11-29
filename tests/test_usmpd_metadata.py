from datetime import datetime
from openpyxl import Workbook
import xml.etree.ElementTree as ET
import zipfile
from scripts.audit_usmpd_metadata import audit,SHEETS


def test_asset_values_are_not_required_and_meeting_dates_not_multiplied(tmp_path):
    w=Workbook();w.remove(w.active)
    for name in SHEETS:
        s=w.create_sheet(name);s.append(['Date','date_time','SP500'])
        s.append([datetime(2026,6,17),'14:00','not a parseable financial outcome'])
        s.append([datetime(2024,1,31),'14:00','another deliberately invalid outcome'])
    p=tmp_path/'dates-only.xlsx';w.save(p)
    # Deliberately invalid numeric asset cells would make a generic workbook
    # reader fail even when its caller requests only date columns.
    with zipfile.ZipFile(p) as z:files={name:z.read(name) for name in z.namelist()}
    ns='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
    for name in files:
        if name.startswith('xl/worksheets/'):
            root=ET.fromstring(files[name])
            for cell in root.iter(ns+'c'):
                if cell.get('r')=='C2':
                    for child in list(cell):cell.remove(child)
                    cell.set('t','n');ET.SubElement(cell,ns+'v').text='deliberately-invalid-financial-number'
            files[name]=ET.tostring(root)
    with zipfile.ZipFile(p,'w') as z:
        for name,value in files.items():z.writestr(name,value)
    r=audit(p)
    assert r['unique_dates_across_all_sheets']==2
    assert r['post_conservative_revision_date_unique_dates']==1
    assert r['financial_outcome_cells_extracted'] is False
    assert r['financial_outcome_cells_converted_to_numbers'] is False
    assert r['asset_nonmissing_coverage_checked'] is False
    assert all(s['rows']==2 for s in r['sheets'].values())
