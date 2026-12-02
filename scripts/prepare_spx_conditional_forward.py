#!/usr/bin/env python3
"""Freeze a metadata-only candidate roster; inspect ZIP directory after roster lock.

Never extracts archive members, parses prices, constructs labels, or scores models.
"""
import argparse
import csv
import hashlib
import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
from zipfile import ZipFile

SAMPLE_ZIP_DATES = {'2026-11-16', '2026-11-17', '2026-11-18', '2026-11-19',
                '2026-11-20', '2026-11-23', '2026-11-24', '2026-11-25',
                '2026-11-27', '2026-11-30'}
# Prior session observed a displayed vendor webpage sample; separate from ZIP receipt.
WEB_SAMPLE_DATES = {'2026-10-01'}
SAMPLE_DATES = SAMPLE_ZIP_DATES | WEB_SAMPLE_DATES
SEP_FREEZE = '2859a745dd285e17b86dd469de701dfd66141f3c1370704fb3570a39680a89d3'
V1_FREEZE = 'a523b9108552e9136b3078caa8e60f1fd9419020d2e8ae7292fd682f940dc87e'
MODEL = {'local_price_checkpoint_sha256': '9124056e5a70e7de717eebc81cd044b0550807e608f62669285b1d8bd1277d02',
         'metadata_checkpoint_sha256': 'c51dc1b01c59f57bf33a1c637d286ede7c20eff291cba991e786c6fe40333f85',
         'sep_text_checkpoint_sha256': 'a427d5fe0a4c322bce07de7d9e7391f94d3383d42c71bb4860336b68a7041f2b',
         'sep_text_selected_passes': 0, 'sep_text_freeze_sha256': SEP_FREEZE,
         'original_v1_freeze_sha256': V1_FREEZE}

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def candidates(path):
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 31:
        raise ValueError('expected exactly 31 audited candidate rows')
    out, seen = [], set()
    for row in rows:
        date, typ, url = row['planned_release_date'], row['type'], row['source_url']
        if row['status'] != '200' or row['official_body_release_date'] != date or row['mapping_status'] != ('matched' if typ == 'fomc_minutes' else 'not applicable'):
            raise ValueError('unverified release mapping')
        m = re.fullmatch(r'(\d{1,2}):(\d\d) (a|p)\.m\. (EST|EDT)', row['official_body_release_time'])
        if not m:
            raise ValueError('unsupported release clock')
        hour = int(m[1]) % 12 + (12 if m[3] == 'p' else 0)
        dt = datetime.fromisoformat(date).replace(hour=hour, minute=int(m[2]), tzinfo=ZoneInfo('America/New_York'))
        if dt.strftime('%Z') != m[4] or dt.minute % 5:
            raise ValueError('clock or timezone mismatch')
        if typ == 'fomc_minutes':
            match = re.search(r'/fomcminutes(\d{8})\.htm$', url)
            eid = 'min_' + match[1] if match else None
        elif typ == 'fomc_statement':
            match = re.search(r'/monetary(\d{8}[a-z])\.htm$', url)
            eid = 'stmt_' + match[1] if match else None
        else:
            raise ValueError('unknown event type')
        if not eid or eid in seen:
            raise ValueError('missing or duplicate event identity')
        seen.add(eid)
        out.append({'event_id': eid, 'type': typ, 'release_et': dt.isoformat(),
                    'decision_et': (dt + timedelta(minutes=5)).isoformat(),
                    'required_first_bar_start_et': (dt - timedelta(minutes=170)).isoformat(),
                    'required_last_bar_start_et': (dt + timedelta(minutes=30)).isoformat(),
                    'required_last_bar_end_et': (dt + timedelta(minutes=35)).isoformat(),
                    'source_url': url, 'current_body_sha256': row['source_sha256'],
                    'release_evidence_url': row['release_evidence_url'],
                    'release_evidence_sha256': row['release_evidence_sha256'],
                    'excluded_exposed_date': date in SAMPLE_DATES,
                    'release_time_text_bytes_verified': False,
                    'market_support_and_independence': 'unverified'})
    return sorted(out, key=lambda x: (x['release_et'], x['event_id']))

def make_roster(path):
    all_rows = candidates(path)
    keep = [r for r in all_rows if not r['excluded_exposed_date']]
    return {'schema': 'spx-conditional-forward-roster-v1',
            'status': 'candidate_roster_only_not_confirmation_ready',
            'metadata_sha256': sha(path), 'excluded_exposed_dates': sorted(SAMPLE_DATES),
            'zip_sample_exposed_dates': sorted(SAMPLE_ZIP_DATES),
            'webpage_sample_exposed_dates': sorted(WEB_SAMPLE_DATES),
            'webpage_exposure_basis': 'prior session observation; conservative pending independent receipt',
            'model_identities': MODEL, 'target': 'decision-close to decision+20 and +30 minute close log returns in basis points',
            'decision': 'official release plus five minutes', 'price_history': '35 legal closed five-minute bars under existing DEC endpoint code',
            'candidate_count': len(keep), 'excluded_candidates': [r for r in all_rows if r['excluded_exposed_date']],
            'candidates': keep, 'market_values_read': False,
            'required_before_any_value_access': ['data acquisition authorization', 'independent date exposure review',
                'freeze final full support windows and exclusions', 'freeze model and analysis code',
                'verify vendor entitlement and cash-SPX bar clock', 'freeze analysis plan and labels access gate'],
            'actual_release_time_text_version_verified': False,
            'independent_confirmation_claim_permitted': False}

def intake(roster_path, expected_sha, archive_path):
    # Gate precedes even opening the archive; this grants only metadata inspection.
    if sha(roster_path) != expected_sha:
        raise ValueError('candidate roster hash mismatch')
    roster = json.loads(Path(roster_path).read_text())
    if (roster.get('schema') != 'spx-conditional-forward-roster-v1' or
        roster.get('status') != 'candidate_roster_only_not_confirmation_ready' or
        roster.get('market_values_read') is not False):
        raise ValueError('invalid roster gate')
    # Hash is over opaque bytes. ZIP central directory only; no member is opened.
    archive_hash = sha(archive_path)
    if archive_hash == 'ae08c134774f3f7b5432de3ed14ebef3358ab9e65f0a57934dd20b9a0d785249':
        raise ValueError('already exposed sample archive is not eligible')
    with ZipFile(archive_path) as z:
        members = [{'name': i.filename, 'uncompressed_bytes': i.file_size,
                    'compressed_bytes': i.compress_size, 'crc32': f'{i.CRC:08x}'} for i in z.infolist()]
    return {'schema': 'spx-vendor-archive-metadata-intake-v1', 'roster_sha256': expected_sha,
            'archive_sha256': archive_hash, 'members': members, 'market_values_read': False,
            'price_support_coverage_verified': False, 'eligible_for_scoring': False,
            'note': 'Opaque archive hash and ZIP directory only. No member or outcome value was opened.'}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('roster'); r.add_argument('--metadata', required=True); r.add_argument('--out', required=True)
    v = sub.add_parser('intake'); v.add_argument('--roster', required=True); v.add_argument('--roster-sha256', required=True); v.add_argument('--archive', required=True); v.add_argument('--out', required=True)
    a = p.parse_args()
    result = make_roster(a.metadata) if a.cmd == 'roster' else intake(a.roster, a.roster_sha256, a.archive)
    out = Path(a.out)
    with out.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, sort_keys=True); f.write('\n')

if __name__ == '__main__': main()
