from types import SimpleNamespace
import hashlib
import json
import numpy as np
import pytest
from scripts.prepare_calendar_optimization_inputs import prepare, validate, sha


def cohort(anchors, year):
    anchors = np.array(anchors, dtype=np.int64); n = len(anchors)
    mask = np.zeros(180, dtype=bool)
    mask[(anchors[:, None] + np.arange(-35, 7)).ravel()] = True
    return SimpleNamespace(anchors=anchors, times=np.datetime64(f'{year}-01-01', 'ns') + anchors * np.timedelta64(5, 'm'),
        history=np.ones((n, 4, 35), dtype=np.float32), returns=np.ones((n, 6)),
        past_minutes=np.zeros((n, 35), dtype=np.float32), used_bar_mask=mask)


def fixture(tmp_path):
    out = tmp_path / 'cache'; folds = {'fit': cohort([35, 36], 2014), 'select': cohort([120, 121], 2016)}
    audit = {'folds': {k: {'retained_windows': len(v.anchors)} for k, v in folds.items()}, 'cross_fold_shared_bars': {'fit_select': 0}}
    config = {'clock': 'decision', 'budget': 60}
    pin = prepare(out, folds, audit, {}, config)
    return out, folds, audit, config, pin


def test_cache_and_overwrite(tmp_path):
    out, folds, audit, config, pin = fixture(tmp_path)
    validate(out, pin, config)
    with pytest.raises(FileExistsError): prepare(out, folds, audit, {}, config)
    with pytest.raises(ValueError, match='configuration'): validate(out, pin, {**config, 'budget': 61})
    with pytest.raises(ValueError, match='manifest hash'): validate(out, '0' * 64, config)


def test_changed_array_bytes_rejected(tmp_path):
    out, _, _, config, pin = fixture(tmp_path)
    p = out / 'fit-returns.npy'; a = np.load(p); a[0, 0] += 1; np.save(p, a)
    with pytest.raises(ValueError, match='hash mismatch'): validate(out, pin, config)


def test_changed_sample_count_rejected_even_if_repinned(tmp_path):
    out, _, _, config, _ = fixture(tmp_path)
    p = out / 'fit-returns.npy'; a = np.load(p)[:1]; np.save(p, a)
    mpath = out / 'manifest.json'; m = json.loads(mpath.read_text())
    m['arrays']['fit']['returns'].update(sha256=sha(p), shape=list(a.shape))
    mpath.write_text(json.dumps(m))
    with pytest.raises(ValueError, match='sample mismatch'): validate(out, sha(mpath), config)


def test_out_of_window_rejected_even_if_repinned(tmp_path):
    out, _, _, config, _ = fixture(tmp_path)
    p = out / 'select-times.npy'; a = np.load(p); a[:] = np.datetime64('2019-01-01', 'ns') + np.arange(len(a)) * np.timedelta64(5, 'm'); np.save(p, a)
    mpath = out / 'manifest.json'; m = json.loads(mpath.read_text()); m['arrays']['select']['times']['sha256'] = sha(p); mpath.write_text(json.dumps(m))
    with pytest.raises(ValueError, match='window boundary'): validate(out, sha(mpath), config)
