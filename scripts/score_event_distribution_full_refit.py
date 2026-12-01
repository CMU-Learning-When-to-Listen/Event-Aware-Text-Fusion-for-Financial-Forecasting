#!/usr/bin/env python3
"""Freeze full-refit predictions and score previously exposed development once.

This is a repeated-development sensitivity, never independent confirmation.
The prediction stage reads no labels; scoring opens labels only after an exclusive
campaign-wide marker. The earlier development pack is reused only as raw price
history and fixed text/metadata inputs, never as latent state or fitted weights.
"""
from __future__ import annotations
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from model.event_distribution_fusion import DistributionPriceTransformer, JointEarlyFusion
from scripts.run_event_distribution_adaptation import forward_event, tensor_state_digest
from scripts.run_event_distribution_score import ARMS, BASES, checked_freeze, metrics_and_contrasts, sha

CAMPAIGN = 'event-distribution-full-refit-v1'
FEATURES_PIN = 'bc526969ad69cf2f0df011599344e36f7fa3ab380efb5cfe08e07901c553ad49'
AUDIT_PIN = '265954387569a13a9819f501ba94f74476eefeb064c9547ed7f5d89f5287a915'
OLD_FREEZE_PIN = '25f1e7c6da1bc8672afae5c128636de89faeee878a36a1f6279c989bc70a8fe2'
LABELS_PIN = '18279c1f4a5ba88ab0849e371abaf39d9482ac7bff08cb299c9fbb1e949205c1'
FOUNDATION_PASSES = {'joint': 9, 'detached': 19}
EVENT_PASSES = {'joint-Metadata': 20, 'joint-Text': 20, 'detached-Metadata': 30, 'detached-Text': 40}
SOURCES = ('scripts/score_event_distribution_full_refit.py', 'scripts/run_event_distribution_score.py',
           'scripts/run_event_distribution_adaptation.py', 'model/event_distribution_fusion.py',
           'model/prediction_token_transformer.py', 'scripts/prepare_calendar_optimization_inputs.py')


def source_hashes():
    return {name: sha(ROOT / name) for name in SOURCES}


def dump_new(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')


def _pin(path, supplied, required=None):
    if not re.fullmatch(r'[0-9a-f]{64}', supplied or '') or (required and supplied != required) or sha(path) != supplied:
        raise ValueError('Pinned file changed or unexpected: ' + str(path))


def scaler_arrays(scaler):
    mean, scale = np.asarray(scaler['mean'], np.float64), np.asarray(scaler['scale'], np.float64)
    if (scaler.get('weighted_all_training') is not True or mean.shape != (15,) or scale.shape != (15,)
            or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any()):
        raise ValueError('Invalid weighted all-training metadata scaler')
    return mean, scale


def remap_metadata(metadata, old_scaler, new_scaler):
    """Reverse stored float32 old z-scores, then apply new scaler in float64."""
    old_mean, old_scale = scaler_arrays(old_scaler)
    mean, scale = scaler_arrays(new_scaler)
    x = np.asarray(metadata)
    if x.shape != (320, 15) or not np.isfinite(x).all():
        raise ValueError('Invalid development metadata')
    out = ((x.astype(np.float64) * old_scale + old_mean - mean) / scale).astype(np.float32)
    if not np.isfinite(out).all(): raise ValueError('Nonfinite transformed metadata')
    return out


def checked_full_freeze(path, pin, manifest_path, manifest_pin):
    _pin(path, pin)
    header = json.loads(path.read_text())
    for entry in (*header.get('arms', {}).values(), *header.get('foundations', {}).values()):
        for key in ('checkpoint_path', 'status_path'):
            rel = Path(entry[key])
            if rel.is_absolute() or not (path.parent / rel).resolve().is_relative_to(path.parent.resolve()):
                raise ValueError('Frozen artifact path outside campaign root')
    fr = checked_freeze(path, pin)
    _pin(manifest_path, manifest_pin)
    m = json.loads(manifest_path.read_text())
    if (fr.get('campaign_id') != CAMPAIGN or fr.get('cache_manifest_sha256') != manifest_pin
            or fr.get('dense_manifest_sha256') != manifest_pin or fr.get('event_audit_sha256') != manifest_pin
            or m.get('schema') != 'event-distribution-full-refit-inputs-v1'
            or m.get('cohort_id') != 'SPX-PX6-CAL-GRID5-DEC-v1' or m.get('retained_windows') != 205201
            or fr.get('scales') != m.get('scales') or fr.get('dense_scales') != m.get('scales')
            or fr.get('event_pack_sha256') != m['event']['sha256']
            or fr.get('validation_or_test_opened') is not False
            or fr.get('metadata_scaler') != m['event']['scaler']):
        raise ValueError('Full-refit freeze, manifest or scales mismatch')
    fold = m['native_three_fold_audit']
    if (fold.get('fold_counts') != {'fit':144244, 'select':36032, 'score':24855}
            or fold.get('safe_union_windows') != 205131 or fold.get('full_only_windows') != 70
            or fold.get('union_is_disjoint_subset') is not True or fold.get('full_only_all_cross_internal_boundaries') is not True):
        raise ValueError('Full-training population reconciliation missing')
    extra = manifest_path.parent / fold['full_only_anchor_times_file']
    _pin(extra, fold['full_only_anchor_times_file_sha256'])
    scaler_arrays(fr['metadata_scaler'])
    scales = fr['scales']; target = np.asarray(scales['targets'], np.float32)
    if target.shape != (6,) or not np.isfinite(target).all() or (target <= 0).any() or not np.isfinite(scales['input']) or scales['input'] <= 0:
        raise ValueError('Invalid full-training scales')
    if set(fr.get('foundations', {})) != set(FOUNDATION_PASSES):
        raise ValueError('Two full-training foundations required')
    for mode, passes in FOUNDATION_PASSES.items():
        base = fr['foundations'][mode]
        cp, status = path.parent / base['checkpoint_path'], path.parent / base['status_path']
        _pin(cp, base['checkpoint_sha256']); _pin(status, base['status_sha256'])
        st = json.loads(status.read_text())
        if (st.get('status') != 'complete' or st.get('mode') != mode or st.get('completed_passes') != passes
                or st.get('examples_seen') != 205201 * passes or st.get('updates') != 101 * passes
                or st.get('checkpoint_sha256') != base['checkpoint_sha256']
                or st.get('final_tensor_sha256') != base['final_tensor_sha256']):
            raise ValueError('Full foundation incomplete: ' + mode)
        state = torch.load(cp, map_location='cpu', weights_only=False)
        if (tensor_state_digest(state['model']) != base['final_tensor_sha256']
                or not torch.equal(state['model']['target_scales'].cpu(), torch.as_tensor(target, dtype=torch.float32))):
            raise ValueError('Foundation tensors or target scales mismatch: ' + mode)
        for suffix in ('Metadata', 'Text'):
            arm = fr['arms'][mode + '-' + suffix]
            if (arm.get('foundation_sha256') != base['checkpoint_sha256']
                    or arm.get('frozen_base_tensor_sha256') != base['final_tensor_sha256']):
                raise ValueError('Arm and foundation mismatch: ' + mode)
    for name, passes in EVENT_PASSES.items():
        arm = fr['arms'][name]
        status = json.loads((path.parent / arm['status_path']).read_text())
        if (arm.get('completed_passes') != passes or arm.get('optimizer_updates') != passes * 6
                or arm.get('examples_seen') != passes * 171 or arm.get('replay_seen') != passes * 6 * 2048
                or status.get('arm') != name or status.get('final_tensor_sha256') != arm['final_tensor_sha256']
                or status.get('frozen_base_tensor_sha256') != arm['frozen_base_tensor_sha256']
                or status.get('completed_passes') != passes or status.get('updates') != passes * 6
                or status.get('examples_seen') != passes * 171 or status.get('replay_seen') != passes * 6 * 2048):
            raise ValueError('Full event exposure mismatch: ' + name)
    return fr, m


def checked_old_inputs(features, feature_pin, audit_path, audit_pin, old_freeze, old_pin):
    _pin(features, feature_pin, FEATURES_PIN); _pin(audit_path, audit_pin, AUDIT_PIN); _pin(old_freeze, old_pin, OLD_FREEZE_PIN)
    audit, old = json.loads(audit_path.read_text()), json.loads(old_freeze.read_text())
    if (audit.get('schema') != 'event-distribution-development-inputs-v1'
            or audit.get('freeze_sha256') != old_pin or audit.get('features_sha256') != feature_pin
            or audit.get('labels_sha256') != LABELS_PIN or audit.get('documents') != 149
            or audit.get('train_donor_documents') != 171
            or old.get('schema') != 'event-distribution-refit-freeze-v1' or old.get('status') != 'complete'):
        raise ValueError('Original development provenance mismatch')
    scaler_arrays(old['metadata_scaler'])
    return audit, old


def validate_features(d):
    if any('target' in k.lower() or 'truth' in k.lower() or 'label' in k.lower() for k in d):
        raise ValueError('Feature file contains outcomes')
    if (d['history'].shape != (320, 4, 35) or d['minutes'].shape != (320, 35)
            or d['metadata'].shape != (320, 15) or not np.array_equal(d['eval_indices'], np.arange(171, 320))
            or len(set(d['event_ids'].astype(str))) != 320):
        raise ValueError('Development population mismatch')
    if not all(np.isfinite(d[k]).all() for k in ('history','minutes','metadata','weights')):
        raise ValueError('Invalid raw development inputs')


def validate_predictions(d):
    ids = np.asarray(d['event_ids']).astype(str)
    instants = np.asarray(d['release_instants']).astype(str)
    weights = np.asarray(d['weights'])
    if ids.shape != (149,) or len(set(ids)) != 149 or instants.shape != (149,) or weights.shape != (149,):
        raise ValueError('Invalid frozen prediction population')
    _, inverse, counts = np.unique(instants, return_inverse=True, return_counts=True)
    if (len(counts) != 139 or len(set(instants.astype('U10'))) != 125
            or not np.isfinite(weights).all() or not np.allclose(weights, 1/counts[inverse], rtol=1e-6, atol=1e-7)):
        raise ValueError('Invalid frozen release instants or weights')
    for name in (*ARMS, *BASES):
        p, q = np.asarray(d[name]), np.asarray(d[name+'_quantiles'])
        if (p.shape != (149, 6) or q.shape != (149, 6, 3) or not np.isfinite(p).all()
                or not np.isfinite(q).all() or np.any(np.diff(q, axis=-1) < 0) or not np.array_equal(p, q[..., 1])):
            raise ValueError('Invalid frozen predictions: ' + name)


def load_checked_model(fr, freeze_path, arm, targets):
    checkpoint = torch.load(freeze_path.parent / fr['arms'][arm]['checkpoint_path'], map_location='cpu', weights_only=False)
    ident = checkpoint['identity']
    if (ident.get('schema') != 'event-distribution-full-event-v1' or ident.get('arm') != arm
            or ident.get('cache_manifest_sha256') != fr['cache_manifest_sha256']
            or ident.get('code_commit') != fr['source_commit'] or checkpoint.get('metadata_scaler') != fr['metadata_scaler']):
        raise ValueError('Refit identity or metadata scaler mismatch: ' + arm)
    model = JointEarlyFusion(targets, foundation=DistributionPriceTransformer(targets))
    model.load_state_dict(checkpoint['model'])
    digest = tensor_state_digest(model.state_dict()); base = tensor_state_digest(model.price.state_dict())
    if (digest != fr['arms'][arm]['final_tensor_sha256'] or base != fr['arms'][arm]['frozen_base_tensor_sha256']
            or not torch.equal(model.price.target_scales.cpu(), torch.as_tensor(targets, dtype=torch.float32))):
        raise ValueError('Refit tensor, foundation or target scale mismatch: ' + arm)
    return model, digest


def check_same_price_path(predictions, quantiles, baseline, points, qs):
    if baseline in predictions and (not np.array_equal(predictions[baseline], points)
                                    or not np.array_equal(quantiles[baseline], qs)):
        raise ValueError('Immutable price path differs within pair')


def predict(a):
    if not re.fullmatch(r'[0-9a-f]{40}', a.code_commit) or subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip() != a.code_commit:
        raise ValueError('Exact prediction source commit required')
    if not 1 <= a.budget_seconds <= 300: raise ValueError('Prediction budget must be 1–300 seconds')
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported(): raise RuntimeError('Exactly one BF16 CUDA GPU required')
    deadline = time.monotonic() + a.budget_seconds
    fr, _ = checked_full_freeze(a.freeze, a.freeze_sha256, a.manifest, a.manifest_sha256)
    if fr.get('source_commit') != a.code_commit: raise ValueError('Full refit and prediction commits differ')
    audit, old = checked_old_inputs(a.features, a.features_sha256, a.audit, a.audit_sha256, a.old_freeze, a.old_freeze_sha256)
    with np.load(a.features, allow_pickle=False) as z:
        if any('target' in k.lower() or 'truth' in k.lower() or 'label' in k.lower() for k in z.files): raise ValueError('Feature file contains outcomes')
        d = {k:z[k].copy() for k in z.files}
    validate_features(d)
    d['metadata'] = remap_metadata(d['metadata'], old['metadata_scaler'], fr['metadata_scaler'])
    indices = d['eval_indices']; targets = fr['scales']['targets']; input_scale = float(fr['scales']['input'])
    a.out.mkdir(parents=True, exist_ok=False)
    device = torch.device('cuda'); predictions = {}; quantiles = {}; fingerprints = {}
    for name in ARMS:
        if time.monotonic() >= deadline: raise TimeoutError('Prediction budget exceeded')
        mode, arm = name.split('-'); model, fingerprints[name] = load_checked_model(fr, a.freeze, name, targets)
        model = model.to(device).eval(); ps=[]; qs=[]; bps=[]; bqs=[]
        with torch.no_grad():
            for start in range(0, len(indices), 32):
                if time.monotonic() >= deadline: raise TimeoutError('Prediction budget exceeded')
                ix = indices[start:start+32]
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    out = forward_event(model, d, ix, device, input_scale, arm == 'Metadata')
                    price = model.price_only(torch.as_tensor(d['history'][ix], device=device, dtype=torch.float32)/input_scale,
                                             torch.as_tensor(d['minutes'][ix], device=device, dtype=torch.float32))
                ps.append(out['median'].float().cpu().numpy()); qs.append(out['quantiles'].float().cpu().numpy())
                bps.append(price['median'].float().cpu().numpy()); bqs.append(price['quantiles'].float().cpu().numpy())
        predictions[name], quantiles[name] = np.concatenate(ps), np.concatenate(qs)
        bp, bq = np.concatenate(bps), np.concatenate(bqs); baseline = mode + '-Price'
        check_same_price_path(predictions, quantiles, baseline, bp, bq)
        predictions[baseline], quantiles[baseline] = bp, bq
        del model
    if time.monotonic() >= deadline: raise TimeoutError('Prediction budget exceeded before freeze')
    arrays={'event_ids':d['event_ids'][indices], 'release_instants':d['release_instants'][indices], 'weights':d['weights'][indices]}
    arrays.update(predictions); arrays.update({k+'_quantiles':v for k,v in quantiles.items()})
    validate_predictions(arrays)
    np.savez_compressed(a.out/'predictions.npz', **arrays)
    dump_new(a.out/'frozen-predictions.json', {'schema':'event-distribution-full-refit-frozen-predictions-v1', 'campaign_id':CAMPAIGN,
        'status':'frozen', 'code_commit':a.code_commit, 'source_sha256':source_hashes(), 'freeze_sha256':a.freeze_sha256,
        'manifest_sha256':a.manifest_sha256, 'old_features_sha256':a.features_sha256, 'old_audit_sha256':a.audit_sha256,
        'old_freeze_sha256':a.old_freeze_sha256, 'labels_sha256':audit['labels_sha256'], 'scales':fr['scales'],
        'metadata_scaler':fr['metadata_scaler'], 'metadata_transform':'float64 reverse old float32 standardized values, apply new scaler, cast float32; original roundoff persists',
        'predictions_sha256':sha(a.out/'predictions.npz'), 'model_tensor_sha256':fingerprints,
        'development_labels_opened':False, 'scope':'repeated-development sensitivity; not independent confirmation',
        'runtime':{'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0)}})


def score(a):
    fr, _ = checked_full_freeze(a.freeze, a.freeze_sha256, a.manifest, a.manifest_sha256)
    receipt_path = a.predictions/'frozen-predictions.json'; _pin(receipt_path, a.predictions_receipt_sha256)
    receipt = json.loads(receipt_path.read_text())
    if (receipt.get('schema') != 'event-distribution-full-refit-frozen-predictions-v1' or receipt.get('campaign_id') != CAMPAIGN
            or receipt.get('status') != 'frozen' or receipt.get('freeze_sha256') != a.freeze_sha256
            or receipt.get('manifest_sha256') != a.manifest_sha256 or receipt.get('source_sha256') != source_hashes()
            or receipt.get('labels_sha256') != LABELS_PIN or receipt.get('development_labels_opened') is not False
            or receipt.get('old_features_sha256') != FEATURES_PIN or receipt.get('old_audit_sha256') != AUDIT_PIN
            or receipt.get('old_freeze_sha256') != OLD_FREEZE_PIN
            or receipt.get('model_tensor_sha256') != {k:fr['arms'][k]['final_tensor_sha256'] for k in ARMS}
            or receipt.get('code_commit') != fr.get('source_commit')
            or subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip() != receipt.get('code_commit')
            or receipt.get('scales') != fr['scales'] or receipt.get('metadata_scaler') != fr['metadata_scaler']):
        raise ValueError('Frozen prediction receipt mismatch')
    _pin(a.predictions/'predictions.npz', receipt['predictions_sha256'])
    with np.load(a.predictions/'predictions.npz', allow_pickle=False) as z:
        d = {k:z[k].copy() for k in z.files}
    validate_predictions(d)
    if a.out.exists(): raise FileExistsError('Score output already exists')
    marker={'campaign_id':CAMPAIGN, 'freeze_sha256':a.freeze_sha256, 'predictions_receipt_sha256':a.predictions_receipt_sha256, 'status':'started'}
    dump_new(a.freeze.parent/'development-scoring-started.json', marker)
    a.out.mkdir(parents=True, exist_ok=False); dump_new(a.out/'scoring-started.json', marker)
    # First label file access only after the exclusive campaign marker.
    _pin(a.labels, LABELS_PIN, LABELS_PIN)
    with np.load(a.labels, allow_pickle=False) as z: ids, y = z['event_ids'].astype(str), z['truth'].copy()
    if len(ids) != 149 or len(set(ids)) != 149 or not np.array_equal(ids, d['event_ids'].astype(str)):
        raise ValueError('Frozen forecast and outcome IDs mismatch')
    instants, weights = d['release_instants'], d['weights']; _, inverse, counts = np.unique(instants.astype(str), return_inverse=True, return_counts=True)
    if (len(set(instants.astype(str))) != 139 or len(set(instants.astype(str).astype('U10'))) != 125
            or not np.allclose(weights, 1/counts[inverse], rtol=1e-6, atol=1e-7)):
        raise ValueError('Release instants, dates or weights changed')
    metrics, contrasts = metrics_and_contrasts(y,{k:d[k] for k in (*ARMS,*BASES)}, {k:d[k+'_quantiles'] for k in (*ARMS,*BASES)},weights,instants)
    np.savez_compressed(a.out/'private-scored-predictions.npz', truth=y, **d)
    dump_new(a.out/'metrics.json', {'schema':'event-distribution-full-refit-development-metrics-v1', 'campaign_id':CAMPAIGN,
        'status':'completed_repeated_development', 'documents':149, 'dates':len(set(instants.astype(str).astype('U10'))),
        'release_instants':len(set(instants.astype(str))), 'metrics':metrics, 'paired_gain':contrasts,
        'primary':'joint-Text_vs_joint-Metadata', 'freeze_sha256':a.freeze_sha256,
        'predictions_receipt_sha256':a.predictions_receipt_sha256, 'private_prediction_sha256':sha(a.out/'private-scored-predictions.npz'),
        'uncertainty':'2000 circular date-block resamples; percentile 95% intervals at 5/10 date blocks; no multiplicity adjustment',
        'limitation':'Repeatedly exposed development outcomes; no independent confirmation or causal component attribution. Historical timing and text versions remain uncertain.'})


def main():
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest='stage',required=True)
    pred=sub.add_parser('predict'); sc=sub.add_parser('score')
    for q in (pred,sc):
        for key in ('freeze','manifest','out'): q.add_argument('--'+key,type=Path,required=True)
        for key in ('freeze-sha256','manifest-sha256'): q.add_argument('--'+key,required=True)
    for key in ('features','audit','old-freeze'): pred.add_argument('--'+key,type=Path,required=True)
    for key in ('features-sha256','audit-sha256','old-freeze-sha256','code-commit'): pred.add_argument('--'+key,required=True)
    pred.add_argument('--budget-seconds',type=int,default=300)
    for key in ('predictions','labels'): sc.add_argument('--'+key,type=Path,required=True)
    sc.add_argument('--predictions-receipt-sha256',required=True)
    a=parser.parse_args(); return predict(a) if a.stage=='predict' else score(a)

if __name__=='__main__': main()
