"""Bounded CPU nonlinear-reader pilot over a frozen dense-price checkpoint.

All head choices use original-training events only. The original validation is
opened for scoring only after every final head has been saved. This is an
exploratory inherited-backbone experiment, not independent confirmation.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import subprocess
import re
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from model.forecast_text_adapter import ForecastJointMLP, PriceQueryTextResidual
from model.prediction_token_transformer import PredictionTokenTransformer
from scripts.encode_fed_qwen_chunks import load_rows, sha
from scripts.audit_fed_text_semantics import EVENT_TYPES, previous_public
from scripts.run_fed_price_text_references import physical_support
from scripts.run_fed_text_information import (full_embeddings, instant_weights,
    weighted_metrics, block_gain, write_json)

RUN_ID = 'fed-joint-reader-pilot-v1'
ARMS = ('PriceOnly', 'MLP-Metadata', 'MLP-Text', 'Attn-Metadata', 'Attn-Text')
SETTINGS = dict(lr=.001, weight_decay=.01, clip_norm=1., max_updates=1000,
    min_updates=250, patience_updates=250, check_every=25, max_arm_seconds=600,
    language_scale=32., hidden_width=32, dropout=.1)

DEC_CHECKPOINT_SHA = '3423133b4394d31529152db7730a34d7ad0af20e723f0e450eed336d2c80aa9a'
DEC_MANIFEST_SHA = '5ff111fd1a6e2cb5b75222d3d7f76a344dbd933f7101b0a50da6330a1efc41f4'
DEC_COMMIT = '876531482b5981134c059453b76a742046cf60be'


def load_dec_checkpoint(args):
    """Verify the immutable full-schedule checkpoint and expose only selected weights."""
    if not getattr(args, 'selection_only', False):
        raise ValueError('DEC adapter only supports train-only selection')
    if (not re.fullmatch(r'[0-9a-f]{40}', args.code_commit) or
            subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip() != args.code_commit):
        raise ValueError('code-commit must equal checkout HEAD')
    if args.dec_manifest is None or sha(args.checkpoint) != DEC_CHECKPOINT_SHA or sha(args.dec_manifest) != DEC_MANIFEST_SHA:
        raise ValueError('DEC checkpoint or input manifest hash mismatch')
    status = json.loads(args.checkpoint_metrics.read_text())
    if (status.get('status') != 'complete' or status.get('mode') != 'cosine' or
            status.get('epoch') != 60 or status.get('best_epoch') != 25 or
            status.get('checkpoint_sha256') != DEC_CHECKPOINT_SHA):
        raise ValueError('DEC completion record mismatch')
    manifest = json.loads(args.dec_manifest.read_text())
    contract = manifest['contract']
    if (contract['clock'] != 'decision' or contract['fit_end'] != '2016-01-01' or
            contract['select_end'] != '2018-01-01' or
            contract['cohort_id'] != 'SPX-PX6-CAL-GRID5-DEC-v1'):
        raise ValueError('DEC fit/select contract mismatch')
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    identity = state['identity']
    if (identity.get('protocol') != 'calendar-full-schedule-v1' or
            identity.get('cache_manifest_sha256') != DEC_MANIFEST_SHA or
            identity.get('code_commit') != DEC_COMMIT or
            identity.get('cohort') != contract['cohort_id'] or
            state.get('mode') != 'cosine' or state.get('epoch') != 60 or
            state.get('cursor') != 0 or state.get('best_epoch') != 25):
        raise ValueError('DEC checkpoint identity mismatch')
    curves = state['curves']
    if (len(curves) != 60 or any(row.get('epoch') != i or not row.get('complete_epoch')
                                 for i, row in enumerate(curves, 1)) or
            min(curves, key=lambda row: row['select_mean_mae_bp'])['epoch'] != 25):
        raise ValueError('DEC selected checkpoint mismatch')
    scales = manifest['scales']
    target = np.asarray(scales['targets'], dtype=float)
    if (not np.isfinite(scales['input']) or scales['input'] <= 0 or target.shape != (6,)
            or not np.isfinite(target).all() or np.any(target <= 0)):
        raise ValueError('Invalid fit-only scales')
    # Strict load catches architecture incompatibility, and never uses last-epoch model.
    model = PredictionTokenTransformer(depth=4, dropout=.1)
    model.load_state_dict(state['best_model'], strict=True)
    return dict(state_dict=state['best_model'], input_scale=scales['input'],
        target_scale=target.tolist(), selected_epoch=25, config=dict(clock='decision',
        code_commit=DEC_COMMIT, folds={'fit': {'upper_bar_end_inclusive': '2016-01-01'},
        'select': {'upper_bar_end_inclusive': '2018-01-01'}})), identity


class PriceResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(128, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, queries):
        return self.head(queries).squeeze(-1)


def chronological_split(rows, supports, boundary='2018-01-01'):
    """Purge all 42 bar endpoints; head dev starts after backbone selection."""
    dates = np.array([r['market_et'][:10] for r in rows])
    cut = pd.Timestamp(boundary, tz='America/New_York').tz_convert('UTC').value
    dev = np.array([i for i, d in enumerate(dates) if d >= boundary and min(supports[i]) >= cut], dtype=int)
    if not len(dev):
        raise ValueError('No eligible post-backbone-selection development events')
    dev_support = set().union(*(supports[i] for i in dev))
    candidates = np.flatnonzero(dates < boundary)
    fit = np.array([i for i in candidates if not supports[i] & dev_support], dtype=int)
    if len(fit) < 20 or len(dev) < 10:
        raise ValueError('Insufficient events for the fixed head chronology')
    shared = set().union(*(supports[i] for i in fit)) & dev_support
    if shared:
        raise ValueError('Inner support intersection')
    return fit, dev, dict(boundary=boundary, fit_documents=len(fit), dev_documents=len(dev),
        fit_dates=len(set(dates[fit])), dev_dates=len(set(dates[dev])),
        fit_purged_documents=len(candidates)-len(fit),
        dev_boundary_excluded_documents=int((dates >= boundary).sum())-len(dev),
        cross_shared_bar_endpoints=0,
        fit_ids_sha256=hashlib.sha256('\n'.join(rows[i]['event_id'] for i in fit).encode()).hexdigest(),
        dev_ids_sha256=hashlib.sha256('\n'.join(rows[i]['event_id'] for i in dev).encode()).hexdigest())


def metadata(rows, lengths):
    if any(r['event_type'] not in EVENT_TYPES for r in rows):
        raise ValueError('Unexpected category outside the predeclared universe')
    previous = previous_public(rows)
    gap = np.zeros(len(rows))
    for i, j in enumerate(previous):
        if j >= 0:
            gap[i] = (pd.Timestamp(rows[i]['market_et'])-pd.Timestamp(rows[j]['market_et'])).total_seconds()/86400
    clock = pd.to_datetime([r['market_et'] for r in rows], utc=True).tz_convert('America/New_York')
    phase = (clock.hour.to_numpy()+clock.minute.to_numpy()/60)/24*2*np.pi
    types = np.eye(5)[[EVENT_TYPES.index(r['event_type']) for r in rows]]
    weekdays = np.eye(5)[clock.weekday]
    return np.column_stack([types, weekdays, np.sin(phase), np.cos(phase),
        np.log1p(lengths), previous >= 0, np.log1p(gap)]).astype(np.float32)


def load_inputs(args):
    pm = json.loads((args.price_cache/'metrics.json').read_text())
    qm = json.loads((args.qwen_cache/'aggregate.json').read_text())
    cm = json.loads(args.checkpoint_metrics.read_text())
    dec = getattr(args, 'backbone_clock', 'embargo') == 'decision'
    if dec:
        state, dec_identity = load_dec_checkpoint(args)
        if (pm.get('clock') != 'decision' or pm.get('documents') != 171 or
                pm.get('cohort_id') != 'FED-PX6TX-ALL-CAL-REL5-DEC-train-v1' or
                pm.get('input_sha256', {}).get('emb_train') !=
                '30d50d2b954bcec22ef58324c353c1753a2dadb807cde1c77e0cb6a0981dd00d' or
                pm.get('input_sha256', {}).get('prices') != dec_identity.get('price_sha256',
                    json.loads(args.dec_manifest.read_text())['contract']['price_sha256'])):
            raise ValueError('DEC train cache clock/cohort/source mismatch')
        if (pm.get('input_sha256', {}).get('train_jsonl') != sha(args.text_dir/'train.jsonl') or
                qm.get('source_jsonl_sha256') != {'train': sha(args.text_dir/'train.jsonl')} or
                set(qm.get('splits', {})) != {'train'} or
                qm.get('input_policy') != 'model-default-v2'):
            raise ValueError('DEC cache/text identity mismatch')
    else:
        if sha(args.checkpoint) != cm['best_checkpoint_sha256']:
            raise ValueError('Checkpoint bytes changed')
        state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    config = state['config']
    source = 'model/prediction_token_transformer.py'
    if not dec and (sha(ROOT/source) != config['source_sha256'][source] or config['clock'] != 'embargo'):
        raise ValueError('Backbone source/clock mismatch')
    if dec and sha(ROOT/source) != dec_identity['sources'][source]:
        raise ValueError('DEC model source mismatch')
    if config['folds']['select']['upper_bar_end_inclusive'] != '2018-01-01':
        raise ValueError('The predeclared head chronology requires selection ending2018')
    prices, rows, chunks, pooled, lengths, supports, files = {}, [], [], [], [], {}, {}
    split_counts = {}
    selection_only = getattr(args, 'selection_only', False)
    splits = ('train',) if selection_only else ('train', 'val')
    for split in splits:
        pfile, tfile = args.price_cache/(split+'.npz'), args.qwen_cache/(split+'.npz')
        for path, expected in [(pfile, pm['private_file_sha256'][pfile.name]),
                               (tfile, qm['private_file_sha256'][tfile.name])]:
            actual = sha(path)
            if actual != expected:
                raise ValueError('Audited price/text cache bytes changed')
            files[split+'_'+('price' if path == pfile else 'text')] = actual
        # NPZ access is lazy: validation returns are not accessed here.
        p, t = np.load(pfile, allow_pickle=False), np.load(tfile, allow_pickle=False)
        prices[split] = p
        by_id = {r['event_id']: r for r in load_rows(args.text_dir, split)}
        ids = p['event_ids'].astype(str)
        if set(ids) != set(by_id) or len(set(ids)) != len(ids):
            raise ValueError('Document identity mismatch')
        rows.extend(by_id[x] for x in ids)
        split_counts[split] = len(ids)
        ti = {x:i for i,x in enumerate(t['event_ids'].astype(str))}
        if set(ti) != set(ids) or len(t['event_ids']) != len(ids):
            raise ValueError('Embedding document membership mismatch')
        order = [ti[x] for x in ids]
        full = full_embeddings(t)
        for i in order:
            a, b = t['doc_offsets'][i:i+2]
            chunks.append(t['chunk_embeddings'][a:b].astype(np.float32))
            pooled.append(full[i].astype(np.float32))
            lengths.append(int(t['doc_token_counts'][i]))
        supports[split] = physical_support(p['anchor_times'], p['past_minutes'])
    n = split_counts['train']
    if not selection_only and set().union(*supports['train']) & set().union(*supports['val']):
        raise ValueError('Cross-split support overlap')
    fit, dev, chronology = chronological_split(rows[:n], supports['train'])
    meta = metadata(rows, np.array(lengths))
    donors = np.array([], dtype=int) if selection_only else previous_public(rows, tuple(EVENT_TYPES))[n:]
    all_ages = []
    for split in splits:
        decision = (pd.DatetimeIndex(prices[split]['anchor_times']).tz_localize('America/New_York')
                    + pd.Timedelta(minutes=5)).tz_convert('UTC')
        age = np.asarray((decision-pd.DatetimeIndex(prices[split]['text_cutoff_utc'])).total_seconds()/60)
        if np.any(age < 0):
            raise ValueError('Text not yet available')
        all_ages.extend(age.tolist())
    data = dict(prices=prices, rows=rows, chunks=chunks, pooled=np.array(pooled),
        metadata=meta, ages=np.array(all_ages), donors=donors, n=n, fit=fit, dev=dev,
        train_truth=prices['train']['returns'][:,[3,5]].copy())
    source_files = ['scripts/run_fed_joint_reader_pilot.py', 'model/forecast_text_adapter.py',
        'model/compact_return.py', source, 'scripts/run_fed_price_text_references.py',
        'scripts/run_fed_text_information.py', 'scripts/audit_fed_text_semantics.py',
        'scripts/encode_fed_qwen_chunks.py']
    audit = dict(run_id=getattr(args, 'run_id', None) or RUN_ID, code_commit=args.code_commit, cohort_id=pm['cohort_id'],
        input_policy=qm.get('input_policy', 'unrecorded'), selection_only=selection_only,
        backbone_clock='decision' if dec else 'embargo',
        backbone_manifest_sha256=DEC_MANIFEST_SHA if dec else None,
        backbone_weight_key='best_model' if dec else 'state_dict',
        backbone_native_identity=dec_identity if dec else None,
        backbone_native_manifest_audit=json.loads(args.dec_manifest.read_text())['audit'] if dec else None,
        settings=SETTINGS, arms=list(ARMS), chronology=chronology,
        split_documents=split_counts, cross_split_shared_bar_endpoints=None if selection_only else 0,
        input_sha256=files, checkpoint_sha256=sha(args.checkpoint),
        checkpoint_source_commit=config['code_commit'], checkpoint_selected_epoch=state['selected_epoch'],
        source_sha256={p:sha(ROOT/p) for p in source_files},
        backbone_fit=config['folds']['fit'], backbone_select=config['folds']['select'],
        correction_scale_bp=float(np.mean(state['target_scale'])),
        future_positions=6, supervised_minutes=[20,30], metadata_features=15,
        head_selection='original-train only; post2018 dev; equal-instant raw20/30MAE; earliest minimum including update0',
        final_fit=('not performed in selection-only mode' if selection_only else
            'all original-train documents; fresh identical initialization; selected number of full-batch updates'),
        paired_design='same module shapes/initial weights/metadata/structure; language channels zero in separately trained metadata arm',
        precision='CPU FP32; inherited backbone originally BF16 autocast',
        original_validation_labels_accessed=False, market_test_scored=False)
    return data, state, audit


def cache_queries(data, state, split):
    model = PredictionTokenTransformer().eval().requires_grad_(False)
    model.load_state_dict(state['state_dict'])
    p = data['prices'][split]
    all_q, all_b = [], []
    with torch.inference_mode():
        for start in range(0, len(p['event_ids']), 64):
            q = model.encode(torch.tensor(p['history'][start:start+64]/state['input_scale']),
                torch.tensor(p['past_minutes'][start:start+64]))[:,35:]
            all_q.append(q.numpy().copy())
            all_b.append((model.readout(q).squeeze(-1)*torch.tensor(state['target_scale'])).numpy().copy())
    # Ordinary new tensors, not inference tensors used later by autograd.
    return torch.tensor(np.concatenate(all_q)), torch.tensor(np.concatenate(all_b))


def design(data, ids, scaler, content_ids=None, remove_language=False):
    """Receiving metadata stays fixed under every language intervention."""
    ids = np.asarray(ids, dtype=int)
    content_ids = ids if content_ids is None else np.asarray(content_ids, dtype=int)
    if len(ids) != len(content_ids) or np.any(content_ids < 0):
        raise ValueError('Invalid intervention donor')
    meta = scaler.transform(data['metadata'][ids]).astype(np.float32)
    counts = [len(data['chunks'][i]) for i in content_ids]
    chunks = np.zeros((len(ids), max(counts), 1039), dtype=np.float32)
    available = np.zeros(chunks.shape[:2], dtype=bool)
    age = np.zeros(chunks.shape[:2], dtype=np.float32)
    for j, (receiver, source) in enumerate(zip(ids, content_ids)):
        count = counts[j]
        if not remove_language:
            chunks[j,:count,:1024] = data['chunks'][source]*SETTINGS['language_scale']
        chunks[j,:count,1024:] = meta[j]
        available[j,:count] = True
        # Source cutoff is recovered from receiver cutoff and exact public times.
        cutoff_delta = (pd.Timestamp(data['rows'][receiver]['text_cutoff_utc'])
                        - pd.Timestamp(data['rows'][source]['text_cutoff_utc'])).total_seconds()/60
        age[j,:count] = data['ages'][receiver] + cutoff_delta
    language = data['pooled'][content_ids]*SETTINGS['language_scale']
    if remove_language:
        language = np.zeros_like(language)
    return dict(pooled=torch.tensor(np.column_stack([language,meta])), chunks=torch.tensor(chunks),
        available=torch.tensor(available),
        order=torch.arange(chunks.shape[1]).float().expand(len(ids),-1), age=torch.tensor(age))


def prediction(model, name, q, base, features, scale):
    if name == 'PriceOnly':
        residual = model(q)
    elif name.startswith('MLP'):
        residual = model(q, features['pooled'])
    else:
        residual = model(q, features['chunks'], features['available'], features['order'], features['age'])
    return base + residual*scale


def objective(pred, truth, weights):
    return ((pred[:,[3,5]]-truth).abs().mean(1)*weights).sum()/weights.sum()


def fit_head(template, name, train, dev, scale, out, updates=None, save_selection=False, dev_ids=None):
    """Full-pass updates; dev only selects duration, never optimizer inputs."""
    model = copy.deepcopy(template)
    opt = torch.optim.AdamW(model.parameters(), lr=SETTINGS['lr'], weight_decay=SETTINGS['weight_decay'])
    records, best, chosen = [], float('inf'), 0
    start = time.monotonic()
    cap = SETTINGS['max_updates'] if updates is None else updates
    last_grad = None
    selected_state = selected_predictions = None
    if save_selection and (dev is None or dev_ids is None or len(dev_ids) != len(dev[0])):
        raise ValueError('Selected artifact requires matching development IDs')
    for step in range(cap+1):
        if step % SETTINGS['check_every'] == 0 or step == cap:
            model.eval()
            with torch.no_grad():
                train_mae = float(objective(prediction(model,name,*train[:3],scale),train[3],train[4]))
                dev_prediction = prediction(model,name,*dev[:3],scale) if dev is not None else None
                dev_mae = float(objective(dev_prediction,dev[3],dev[4])) if dev is not None else None
            records.append(dict(update=step, train_mae_bp=train_mae, dev_mae_bp=dev_mae,
                gradient_norm_preclip=last_grad, elapsed_seconds=time.monotonic()-start))
            if dev is not None and dev_mae < best:
                best, chosen = dev_mae, step
                if save_selection:
                    selected_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    selected_predictions = dev_prediction[:, [3, 5]].detach().cpu().numpy().copy()
            if (dev is not None and step >= SETTINGS['min_updates']
                    and step-chosen >= SETTINGS['patience_updates']):
                break
        if step == cap:
            break
        if time.monotonic()-start > SETTINGS['max_arm_seconds']:
            write_json(out, dict(status='time_cap_before_validation', curve=records))
            raise RuntimeError('Bounded CPU arm exceeded cap; validation not scored')
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = objective(prediction(model,name,*train[:3],scale),train[3],train[4])/scale
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite training loss')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),SETTINGS['clip_norm'],error_if_nonfinite=True)
        last_grad = float(norm)
        opt.step()
    result = dict(selected_updates=chosen if dev is not None else cap, completed_updates=step,
        examples_seen=step*len(train[0]), curve=records, elapsed_seconds=time.monotonic()-start,
        parameters=sum(p.numel() for p in model.parameters()),
        stop_reason=('development_patience' if step < cap else 'fixed_update_cap'))
    write_json(out,result)
    if save_selection:
        torch.save({'state_dict': selected_state, 'selected_updates': chosen},
                   out.with_name(out.stem + '-private-selected.pt'))
        np.savez_compressed(out.with_name(out.stem + '-private-dev.npz'),
            predictions=selected_predictions, truth=dev[3].detach().cpu().numpy(),
            weights=dev[4].detach().cpu().numpy(), event_ids=np.asarray(dev_ids))
    return model, result


def run(args):
    args.out.mkdir(parents=True,exist_ok=True)
    if (args.out/'validation-started.json').exists() or (args.out/'selection.json').exists():
        raise ValueError('Existing completed/partial fitting; preserve outputs and do not rerun validation')
    torch.set_num_threads(4)
    torch.manual_seed(0)
    data, state, audit = load_inputs(args)
    path = args.out/'audit.json'
    encoded = json.dumps(audit,indent=2,sort_keys=True,allow_nan=False)+'\n'
    if not args.audit_only and (not path.exists() or sha(path)!=args.reviewed_audit_sha256 or path.read_text()!=encoded):
        raise ValueError('Full fitting requires the exact reviewed audit')
    path.write_text(encoded)
    if args.audit_only:
        print(json.dumps(dict(audit_sha256=sha(path),chronology=audit['chronology'],splits=audit['split_documents'])),flush=True)
        return
    templates = dict(PriceOnly=PriceResidual(), MLP=ForecastJointMLP(text_dim=1039),
        Attn=PriceQueryTextResidual(text_dim=1039))
    torch.save({k:v.state_dict() for k,v in templates.items()},args.out/'private-initial-weights.pt')
    q, base = cache_queries(data,state,'train')
    np.savez_compressed(args.out/'private-train-states.npz',queries=q.numpy(),base=base.numpy())
    n, fit, dev = data['n'], data['fit'], data['dev']
    train_ids = np.arange(n)
    def weight(ids):
        return torch.tensor(instant_weights([data['rows'][i]['market_et'] for i in ids]),dtype=torch.float32)
    scale = audit['correction_scale_bp']
    selected, inner = {}, {}
    inner_scaler = StandardScaler().fit(data['metadata'][fit],sample_weight=weight(fit).numpy())
    models = {}
    truth = torch.tensor(data['train_truth'],dtype=torch.float32)
    for name in ARMS:
        group = name.split('-')[0]
        language_removed = name.endswith('Metadata')
        template = templates[group]
        fit_features = design(data,fit,inner_scaler,remove_language=language_removed)
        dev_features = design(data,dev,inner_scaler,remove_language=language_removed)
        # Paired heads also receive the same dropout realization sequence.
        torch.manual_seed(100)
        selection_artifacts = (dict(save_selection=True, dev_ids=[data['rows'][i]['event_id'] for i in dev])
                               if getattr(args, 'backbone_clock', 'embargo') == 'decision' else {})
        _, trace = fit_head(template,name,(q[fit],base[fit],fit_features,truth[fit],weight(fit)),
            (q[dev],base[dev],dev_features,truth[dev],weight(dev)),scale,args.out/(name+'-inner.json'),
            **selection_artifacts)
        selected[name], inner[name] = trace['selected_updates'], trace
        print(json.dumps(dict(arm=name,phase='inner_complete',selected_updates=selected[name],
            completed_updates=trace['completed_updates'],last_train_mae_bp=trace['curve'][-1]['train_mae_bp'],
            best_dev_mae_bp=min(r['dev_mae_bp'] for r in trace['curve']))),flush=True)
    write_json(args.out/'selection.json',dict(selected_updates=selected,audit_sha256=sha(path),inner=inner))
    if getattr(args, 'selection_only', False):
        return
    final_scaler = StandardScaler().fit(data['metadata'][:n],sample_weight=weight(train_ids).numpy())
    for name in ARMS:
        group = name.split('-')[0]
        features = design(data,train_ids,final_scaler,remove_language=name.endswith('Metadata'))
        torch.manual_seed(100)
        model, trace = fit_head(templates[group],name,(q,base,features,truth,weight(train_ids)),None,
            scale,args.out/(name+'-final.json'),updates=selected[name])
        models[name] = model.eval()
        torch.save(dict(state_dict=model.state_dict(),metadata_mean=final_scaler.mean_,
            metadata_scale=final_scaler.scale_,audit_sha256=sha(path),selected_updates=selected[name]),
            args.out/(name+'-private-final.pt'))
        print(json.dumps(dict(arm=name,phase='final_fit_complete',updates=selected[name])),flush=True)
    frozen = dict(selected_updates=selected,audit_sha256=sha(path),
        final_checkpoint_sha256={k:sha(args.out/(k+'-private-final.pt')) for k in ARMS})
    write_json(args.out/'validation-started.json',frozen)
    # First and only validation label access in this runner, after all choices/fits.
    y = data['prices']['val']['returns'][:,[3,5]].copy()
    vq, vb = cache_queries(data,state,'val')
    val_ids = np.arange(n,len(data['rows']))
    pred = {'FrozenPrice':vb[:,[3,5]].numpy()}
    controls = {}
    eligible = data['donors'] >= 0
    with torch.no_grad():
        for name, model in models.items():
            feature = design(data,val_ids,final_scaler,remove_language=name.endswith('Metadata'))
            pred[name] = prediction(model,name,vq,vb,feature,scale)[:,[3,5]].numpy()
            if name.endswith('Text'):
                removed = design(data,val_ids,final_scaler,remove_language=True)
                controls[name+'-language-removed'] = prediction(model,name,vq,vb,removed,scale)[:,[3,5]].numpy()
                donor_features = design(data,val_ids[eligible],final_scaler,content_ids=data['donors'][eligible])
                controls[name+'-past-donor'] = prediction(model,name,vq[eligible],vb[eligible],donor_features,scale)[:,[3,5]].numpy()
    instants = np.array([data['rows'][i]['market_et'] for i in val_ids])
    w = instant_weights(instants)
    pairs = [('PriceOnly','FrozenPrice'), ('MLP-Metadata','PriceOnly'), ('Attn-Metadata','PriceOnly'),
        ('MLP-Text','MLP-Metadata'),('Attn-Text','Attn-Metadata'),('Attn-Text','MLP-Text')]
    contrasts = {a+'_vs_'+b:{str(k):block_gain(y,pred[b],pred[a],instants,k) for k in (5,10)} for a,b in pairs}
    for name in ('MLP-Text','Attn-Text'):
        contrasts[name+'_true_vs_language_removed'] = {str(k):block_gain(y,controls[name+'-language-removed'],pred[name],instants,k) for k in (5,10)}
        contrasts[name+'_true_vs_past_donor'] = {str(k):block_gain(y[eligible],controls[name+'-past-donor'],pred[name][eligible],instants[eligible],k) for k in (5,10)}
    np.savez_compressed(args.out/'private-val-predictions.npz',truth=y,market_et=instants,
        event_ids=np.array([data['rows'][i]['event_id'] for i in val_ids]),weights=w,
        donor_indices=data['donors'],donor_eligible=eligible,**pred,**controls)
    metrics = dict(audit=audit,selected_updates=selected,inner_selection=inner,
        validation={k:weighted_metrics(y,v,w) for k,v in pred.items()},paired_gain=contrasts,
        control_validation={k:weighted_metrics(y[eligible] if k.endswith('past-donor') else y,v,
            w[eligible] if k.endswith('past-donor') else w) for k,v in controls.items()},
        donor_eligible_documents=int(eligible.sum()),validation_evaluations=1,market_test_scored=False,
        environment=dict(torch=torch.__version__,numpy=np.__version__,device='cpu',threads=4),
        limitations=['Exploratory reused validation; one inherited checkpoint; no independent confirmation or multiplicity correction.',
            'Inherited price checkpoint fits2008-2015/selects2016-2017; original head dev2018-2019 has previous project-level analysis exposure.',
            '171 training documents/165dates versus up to224k head parameters; zero-step is eligible and overfitting is an expected possibility.',
            'Fixed FP32 reader pilot is not final price optimization, early fusion, or a claim that frozen states are financially sufficient.',
            'Metadata partners match nominal shapes/initialization but effective active feature capacity differs.',
            'Past-donor intervention changes content and, for attention, chunk structure/age; not a causal counterfactual.',
            'Modern text-encoder vintage, source/model_text scope, and inferred vendor bar clock remain.'])
    write_json(args.out/'metrics.json',metrics)
    print(json.dumps(dict(validation=metrics['validation'],selected_updates=selected)),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('price-cache','qwen-cache','text-dir','checkpoint','checkpoint-metrics','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--code-commit',required=True)
    parser.add_argument('--audit-only',action='store_true')
    parser.add_argument('--selection-only',action='store_true', help='Select using training data only; skip final refit and validation')
    parser.add_argument('--run-id', help='Identifier recorded in the audit')
    parser.add_argument('--backbone-clock', choices=('embargo', 'decision'), default='embargo')
    parser.add_argument('--dec-manifest', type=Path)
    parser.add_argument('--reviewed-audit-sha256')
    run(parser.parse_args())
