import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/validate_confirmation_manifest.py'
spec = importlib.util.spec_from_file_location('confirmation', SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def fixture(tmp_path):
    def file(name, content):
        path = tmp_path / name
        path.write_text(content)
        return {'path': name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    support = file('support.csv', 'event_id,split,support_start,support_end,decision_time,text_available_time,release_instant,release_date\ne1,confirmation,2025-01-01T00:00:00Z,2025-01-01T01:00:00Z,2025-01-01T00:30:00Z,2025-01-01T00:29:00Z,2025-01-01T00:29:00Z,2024-12-31\n')
    exposure = file('exposure.csv', 'support_start,support_end\n2024-01-01T00:00:00Z,2024-01-01T01:00:00Z\n')
    h = hashlib.sha256(b'e1\n').hexdigest()
    artifact = file('artifact.bin', 'opaque')
    rules = dict(mod.RULES, absolute_threshold_bp=0.1, exclusion_rule='predeclared missing timing', failure_rule='report incomplete', precision_audit='training-only candidate dependent', bootstrap_seed=23)
    candidates = [dict(role=role, id=role, source=artifact, weights=artifact, input=artifact, event_ids_sha256=h, support_sha256=support['sha256'], exposure_unit='full_passes', exposure=1) for role in sorted(mod.ROLES)]
    return dict(schema_version=1, status='confirmation_ready', rules=rules, cohort=dict(id='TEST-SPY-v1', instrument='SPY', original_spx_cohort_id='TEST-SPX-v1', source='verified source', exposure_audit='complete', version_evidence='available version', release_date_cluster_precision='training audit', event_ids_sha256=h, independent_confirmation=True, known_prior_outcome_exposure=False), candidates=candidates, support=support, exposure=exposure)


def test_valid_and_freeze_refuses_overwrite(tmp_path):
    m = fixture(tmp_path)
    assert mod.validate(m, tmp_path) == []
    path = tmp_path / 'manifest.json'; path.write_text(json.dumps(m))
    freeze = tmp_path / 'freeze.json'
    assert subprocess.run([sys.executable, str(SCRIPT), str(path), '--freeze', str(freeze)], capture_output=True).returncode == 0
    assert json.loads(freeze.read_text())['validation']['ready']
    assert subprocess.run([sys.executable, str(SCRIPT), str(path), '--freeze', str(freeze)], capture_output=True).returncode != 0


def test_guards(tmp_path):
    m = fixture(tmp_path)
    m['candidates'][0]['event_ids_sha256'] = '0' * 64
    m['candidates'][1]['weights'] = None
    m['candidates'][2]['exposure_unit'] = 'hours'
    m['rules']['primary_endpoint'] = 'mean_mae_5_10_15_20_25_30_bp'
    m['cohort']['known_prior_outcome_exposure'] = True
    m['cohort']['id'] = 'SPX-CASH-v1'
    errors = mod.validate(m, tmp_path)
    for text in ('unequal event IDs', 'weights: missing', 'budget unit unclear', 'rule mismatch', 'prior outcome exposure', 'SPY/cash SPX'):
        assert any(text in e for e in errors), errors


def test_temporal_overlap_and_cutoff(tmp_path):
    m = fixture(tmp_path)
    p = tmp_path / 'support.csv'
    p.write_text(p.read_text().replace('00:29:00Z,2025-01-01T00:29:00Z', '00:31:00Z,2025-01-01T00:29:00Z') + 'e2,train,2025-01-01T00:30:00Z,2025-01-01T02:00:00Z,2025-01-01T00:30:00Z,2025-01-01T00:29:00Z,2025-01-01T00:29:00Z,2024-12-31\n')
    m['support']['sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()
    for c in m['candidates']: c['support_sha256'] = m['support']['sha256']
    p = tmp_path / 'exposure.csv'; p.write_text('support_start,support_end\n2025-01-01T00:10:00Z,2025-01-01T00:20:00Z\n')
    m['exposure']['sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()
    errors = mod.validate(m, tmp_path)
    for text in ('text availability outside release-to-decision interval', 'cross-split full support overlap', 'previously exposed price support overlap', 'event ID hash mismatch'):
        assert any(text in e for e in errors), errors


def test_template_reports_missing_and_never_freezes(tmp_path):
    template = SCRIPT.parents[1] / 'experiments/confirmation-v1/manifest.template.json'
    out = tmp_path / 'freeze.json'
    run = subprocess.run([sys.executable, str(SCRIPT), str(template), '--freeze', str(out)], capture_output=True, text=True)
    report = json.loads(run.stdout)
    assert run.returncode == 1 and not report['ready'] and not out.exists()
    assert any('support: missing file reference' in e for e in report['errors'])


def test_schema_nonfinite_and_time_metadata(tmp_path):
    m = fixture(tmp_path)
    m['schema_version'] = 2
    m['rules']['absolute_threshold_bp'] = float('nan')
    m['candidates'][0]['exposure'] = float('inf')
    p = tmp_path / 'support.csv'
    p.write_text(p.read_text().replace(',confirmation,', ',train,').replace('00:29:00Z,2024-12-31', '00:29:00Z,2025-01-01').replace('00:29:00Z,2025-01-01T00:29:00Z', '00:28:00Z,2025-01-01T00:29:00Z').replace('00:30:00Z,2025-01-01T00:28:00Z', '02:30:00Z,2025-01-01T00:28:00Z'))
    m['support']['sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()
    for c in m['candidates']: c['support_sha256'] = m['support']['sha256']
    p = tmp_path / 'exposure.csv'
    p.write_text('support_start,support_end\n2024-01-01T02:00:00Z,2024-01-01T01:00:00Z\n')
    m['exposure']['sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()
    errors = mod.validate(m, tmp_path)
    for text in ('unsupported schema', 'absolute threshold', 'exposure missing', 'non-confirmation split', 'decision outside', 'text availability outside', 'release date does not match', 'invalid exposure interval'):
        assert any(text in e for e in errors), (text, errors)
