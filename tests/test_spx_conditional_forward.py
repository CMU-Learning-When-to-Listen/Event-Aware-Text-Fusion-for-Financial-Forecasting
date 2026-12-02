import json
import zipfile
from pathlib import Path

import pytest
from scripts.prepare_spx_conditional_forward import candidates, intake, make_roster, sha

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / 'results/fed-recent-source-audit-v1/metadata.csv'

def test_roster_clock_exposure_and_unproven_text():
    r = make_roster(META)
    assert r['candidate_count'] == 30
    assert len(r['excluded_candidates']) == 1
    assert r['excluded_candidates'][0]['event_id'] == 'min_20261028'
    assert sum(x['type'] == 'fomc_minutes' for x in r['candidates']) == 15
    assert all(not x['release_time_text_bytes_verified'] for x in r['candidates'])
    winter = next(x for x in r['candidates'] if x['event_id'] == 'min_20241218')
    summer = next(x for x in r['candidates'] if x['event_id'] == 'stmt_20250618a')
    assert winter['decision_et'].endswith('14:05:00-05:00')
    assert winter['required_first_bar_start_et'].endswith('11:10:00-05:00')
    assert winter['required_last_bar_start_et'].endswith('14:30:00-05:00')
    assert winter['required_last_bar_end_et'].endswith('14:35:00-05:00')
    assert '2026-10-01' in r['webpage_sample_exposed_dates']
    assert '2026-10-01' not in r['zip_sample_exposed_dates']
    assert summer['decision_et'].endswith('14:05:00-04:00')
    assert r['model_identities']['sep_text_selected_passes'] == 0
    assert not r['independent_confirmation_claim_permitted']

def test_intake_gate_precedes_archive_access(tmp_path):
    r = tmp_path / 'roster.json'
    r.write_text(json.dumps(make_roster(META)))
    with pytest.raises(ValueError, match='hash mismatch'):
        intake(r, '0' * 64, tmp_path / 'nonexistent.zip')
    archive = tmp_path / 'dummy.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('simulated.csv', 'synthetic sentinel,not market values')
    result = intake(r, sha(r), archive)
    assert result['members'][0]['name'] == 'simulated.csv'
    assert result['market_values_read'] is False
    assert result['eligible_for_scoring'] is False

def test_reject_altered_clock(tmp_path):
    p = tmp_path / 'source.csv'
    p.write_text(META.read_text().replace('2:00 p.m. EST', '2:00 p.m. EDT', 1))
    with pytest.raises(ValueError, match='timezone mismatch'):
        candidates(p)
