import importlib.util
from pathlib import Path
spec=importlib.util.spec_from_file_location('audit',Path(__file__).resolve().parents[1]/'scripts/audit_fed_text_versions.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)

def test_statement_scope_and_policy():
    data=b'''<div id="article"><div class="col-xs-12 col-sm-8 col-md-8"><p>The Committee decided to lower the target range for the federal funds rate by 1/4 percentage point to 3-1/2 to 3-3/4 percent.</p><p>For media inquiries call 202-452-2955.</p><p><a href="/note">Implementation Note</a></p></div></div><a href="/release.pdf">PDF</a>'''
    ps,pdf,impl=audit.extract(data,'fomc_statement'); info,_=audit.policy(ps)
    assert len(ps)==1 and impl and pdf==['https://www.federalreserve.gov/release.pdf']
    assert info=={'direction':'lower','target_range':'found','basis_points':'not_explicit'}

def test_unknown_and_missing_article():
    assert audit.policy(['No policy decision.'])[0]['direction']=='unknown'
    try: audit.extract(b'<p>navigation</p>','fomc_minutes')
    except ValueError: pass
    else: raise AssertionError('missing article must fail closed')

def test_pdf_comparison_first_page_scope_and_numbers():
    result=audit.compare_pdf('Target 4 percent.', 'Target 4 percent.\fImplementation 9 percent.', 'fomc_statement')
    assert result['first_page_normalized_word_similarity']==1.0
    assert result['html_number_occurrences_in_pdf']==1
    assert result['pdf_number_occurrences']==2
    assert result['first_page_html_number_occurrences_in_pdf']==1

def test_pdf_comparison_minutes_no_first_page_field():
    result=audit.compare_pdf('Value 3.', 'Value 3.', 'fomc_minutes')
    assert result['normalized_word_similarity']==1.0
    assert 'first_page_normalized_word_similarity' not in result

def test_existing_output_is_never_overwritten(tmp_path):
    import subprocess,sys
    out=tmp_path/'existing';out.mkdir();marker=out/'marker';marker.write_text('preserve')
    run=subprocess.run([sys.executable,str(Path(audit.__file__)), '--metadata','unused', '--snapshots','unused', '--out',str(out), '--private',str(tmp_path/'private')],capture_output=True,text=True)
    assert run.returncode != 0 and marker.read_text()=='preserve'
    assert not (tmp_path/'private').exists()

def test_archive_comparison_rejects_wrong_hashes():
    import pytest
    row={'source_sha256':'bad','release_evidence_sha256':'bad'}
    with pytest.raises(ValueError, match='hash mismatch'):
        audit.compare_archive(row,{'sha256':'bad'},b'fake',b'current',b'release')
