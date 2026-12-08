"""Verify the archived report/figure bytes and numeric training histories."""
from pathlib import Path
import csv
import hashlib
import json
import math

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def numeric_tree(value):
    if isinstance(value, dict):
        return all(numeric_tree(x) for x in value.values())
    if isinstance(value, list):
        return all(numeric_tree(x) for x in value)
    return value is None or isinstance(value, (int, float)) and math.isfinite(value)


def main():
    manifest = json.loads((HERE / 'archive-manifest.json').read_text())
    for item in manifest['files']:
        path = ROOT / item['path']
        assert path.is_file(), item['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], item['path']
    index = json.loads((HERE / 'training-curve-index.json').read_text())
    for item in index['records']:
        path = ROOT / item['path']
        curve = json.loads(path.read_text())
        assert len(curve) == item['row_count'], item['path']
        assert numeric_tree(curve), item['path']
        assert item['recorded_mirror_hash_matches'], item['path']
    with (HERE / 'source-evidence/native-text-learning-curve.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    assert [int(x['pass_index']) for x in rows] == list(range(0, 201, 10))
    best = min(rows, key=lambda x: float(x['selection_mae_bp']))
    assert int(best['pass_index']) == 0
    assert int(rows[-1]['updates']) == 800
    for identifier in ('01-information-clock', '02-staged-architecture', '03-comparisons',
                       '04-fit-and-selection', '05-price-transfer', '06-regularization'):
        for ext in ('svg', 'png', 'pdf'):
            assert (HERE / 'figures' / (identifier + '.' + ext)).is_file()
    print(f"Verified {len(manifest['files'])} files, {len(index['records'])} source histories, "
          'six figure sets and the 21-checkpoint selection result.')


if __name__ == '__main__':
    main()
