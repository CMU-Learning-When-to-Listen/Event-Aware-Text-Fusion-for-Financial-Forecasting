#!/usr/bin/env python3
"""Train-only DEC parsed-policy residual comparison, with a late-target gate."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from scripts.encode_fed_qwen_chunks import load_rows, sha
from scripts.run_fed_text_information import instant_weights, weighted_metrics
from scripts.run_fed_joint_reader_pilot import metadata

ID = 'fed-parsed-policy-return-v1'
ALPHAS = (1., 100., 10000.)
ARMS = ('metadata', 'parsed')
SOURCES = ('scripts/run_fed_parsed_policy_return.py', 'scripts/run_fed_joint_reader_pilot.py',
           'scripts/run_fed_convex_mae_reference.py', 'scripts/run_fed_price_text_references.py',
           'scripts/run_fed_text_information.py', 'scripts/audit_fed_text_semantics.py',
           'scripts/encode_fed_qwen_chunks.py')


def write(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+'\n')


def id_hash(ids):
    return hashlib.sha256('\n'.join(map(str, ids)).encode()).hexdigest()


def extractor():
    path = ROOT/'results/fed-numeric-content-probe-v1/run.py'
    spec = importlib.util.spec_from_file_location('frozen_numeric_extractor', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, sha(path)


def content_features(rows):
    mod, _ = extractor()
    labels = [mod.extract(row) for row in rows]
    if sum(x is not None for x in labels) != 71:
        raise ValueError('Explicit policy extraction count mismatch')
    values = np.zeros((len(rows), 7), dtype=float)
    masks = np.zeros((len(rows), 2), dtype=float)
    for i, row in enumerate(rows):
        current = labels[i]
        if current is None:
            continue
        masks[i, 0] = 1
        values[i, :2] = (current['lower'], current['upper'])
        values[i, 2 + ('lower', 'maintain', 'raise').index(current['action'])] = 1
        cutoff = pd.Timestamp(row['text_cutoff_utc']); market = pd.Timestamp(row['market_et'])
        candidates = [j for j, prev in enumerate(labels) if prev is not None and
            pd.Timestamp(rows[j]['text_cutoff_utc']) < cutoff and pd.Timestamp(rows[j]['market_et']) < market and
            pd.Timestamp(rows[j]['market_et']) + pd.Timedelta(minutes=5) < cutoff]
        if candidates:
            j = max(candidates, key=lambda k:(pd.Timestamp(rows[k]['market_et']), rows[k]['event_id']))
            masks[i, 1] = 1
            values[i, 5:] = (current['lower'] - labels[j]['lower'], current['upper'] - labels[j]['upper'])
    return masks, values


def supports(anchor_times):
    """All 42 conservative union-support endpoints; no target values."""
    ends = ((pd.DatetimeIndex(anchor_times).tz_localize('America/New_York') + pd.Timedelta(minutes=5))
            .tz_convert('UTC').tz_localize(None).to_numpy())
    return ends


def conservative_supports(anchor_times, past_minutes):
    from scripts.run_fed_price_text_references import physical_support
    base = physical_support(anchor_times, past_minutes)
    return base


def purge(indices, later, support):
    later_bars = set().union(*(support[i] for i in later))
    return np.array([i for i in indices if not support[i] & later_bars], dtype=int)


def feature_arrays(queries, meta, masks, values):
    if queries.shape[1:] != (6, 128) or meta.shape[1] != 15 or masks.shape[1] != 2 or values.shape[1] != 7:
        raise ValueError('Unexpected feature schema')
    common = np.concatenate([meta, masks], axis=1)
    return [np.column_stack([queries[:,h,:], common]) for h in (3,5)], values


def _read_z(path):
    with np.load(path, allow_pickle=False) as z:
        return {k:z[k].copy() for k in z.files}


def partition(a):
    """Trusted staging reads original train targets, writes no result metrics."""
    if a.out.exists(): raise FileExistsError(a.out)
    pm=json.loads((a.price_cache/'metrics.json').read_text())
    qm=json.loads((a.qwen_cache/'aggregate.json').read_text())
    pf=a.price_cache/'train.npz'; qf=a.qwen_cache/'train.npz'
    if (pm.get('clock') != 'decision' or pm.get('documents') != 171 or
        sha(pf)!=pm['private_file_sha256']['train.npz'] or
        qm.get('input_policy')!='model-default-v2' or sha(qf)!=qm['private_file_sha256']['train.npz']):
        raise ValueError('Audited DEC or Qwen train cache mismatch')
    if sha(a.states)!=a.states_sha256: raise ValueError('Frozen price-state hash mismatch')
    rows0=load_rows(a.text_dir,'train'); mapping={r['event_id']:r for r in rows0}
    if qm['source_jsonl_sha256'] != {'train':sha(a.text_dir/'train.jsonl')}:
        raise ValueError('Text source mismatch')
    with np.load(pf,allow_pickle=False) as p, np.load(qf,allow_pickle=False) as q, np.load(a.states,allow_pickle=False) as z:
        ids=p['event_ids'].astype(str); qids=q['event_ids'].astype(str)
        if len(ids)!=171 or len(set(ids))!=171 or set(ids)!=set(mapping) or len(qids)!=171 or len(set(qids))!=171 or set(qids)!=set(ids):
            raise ValueError('Cohort membership mismatch')
        rows=[mapping[x] for x in ids]; order={x:i for i,x in enumerate(qids)}
        meta=metadata(rows,q['doc_token_counts'][[order[x] for x in ids]])
        masks,values=content_features(rows)
        queries,base=z['queries'].copy(),z['base'].copy()
        if queries.shape!=(171,6,128) or base.shape!=(171,6): raise ValueError('Price-state shape mismatch')
        anchors=p['anchor_times'].copy(); minutes=p['past_minutes'].copy()
        targets=p['returns'][:,[3,5]].astype(float)
    # Reconstruct j-35 from the separately audited EMB cache, checking the
    # 34 shared observed bar endpoints and same anchors/IDs. Do not read returns.
    emb_path=a.emb_cache/'train.npz'
    emb_metrics=json.loads((a.emb_cache/'metrics.json').read_text())
    if sha(emb_path) != '30d50d2b954bcec22ef58324c353c1753a2dadb807cde1c77e0cb6a0981dd00d' or emb_metrics['private_file_sha256']['train.npz'] != sha(emb_path):
        raise ValueError('Frozen EMB cache mismatch')
    with np.load(emb_path,allow_pickle=False) as emb:
        emb_minutes=emb['past_minutes']
        if (not np.array_equal(emb['event_ids'].astype(str),ids) or
            not np.array_equal(emb['anchor_times'].astype(str),anchors.astype(str)) or
            not np.array_equal(emb_minutes[:,1:],minutes[:,:-1])):
            raise ValueError('DEC/EMB physical support mismatch')
        first=supports(anchors).astype('datetime64[ns]').astype(np.int64) + emb_minutes[:,0].astype(np.int64)*60*1000000000
    times=np.array([r['market_et'] for r in rows]); dates=np.array([x[:10] for x in times])
    early=dates<'2018-01-01'; late=~early
    if early.sum()!=114 or late.sum()!=57: raise ValueError('Unexpected 114/57 chronology')
    a.out.mkdir(parents=True,mode=0o700,exist_ok=False)
    np.savez_compressed(a.out/'features.npz',event_ids=ids,market_et=times,queries=queries,base=base,
        metadata=meta,masks=masks,values=values,anchor_times=anchors,past_minutes=minutes,
        first_union_endpoint_utc_ns=first)
    for name,mask in [('early',early),('late',late)]:
        np.savez_compressed(a.out/(name+'-targets.npz'),event_ids=ids[mask],returns=targets[mask])
    files={p.name:sha(p) for p in a.out.iterdir() if p.is_file()}
    _, extractor_sha=extractor()
    write(a.out/'input-manifest.json',dict(id=ID,files=files,ids_sha256=id_hash(ids),
        extractor_sha256=extractor_sha, source_sha256={p:sha(ROOT/p) for p in SOURCES},
        feature_columns={'shared_masks':['current_extractable','past_change_available'],
                         'parsed':['target_lower','target_upper','action_lower','action_maintain','action_raise','lower_change','upper_change']},
        price_sha256=sha(pf), qwen_sha256=sha(qf),
        states_sha256=sha(a.states),emb_support_sha256=sha(emb_path),
        train_text_sha256=sha(a.text_dir/'train.jsonl'),targets='trusted chronological partition only'))


def validate_features(a):
    manifest=json.loads(a.manifest.read_text())
    path=a.manifest.parent/'features.npz'
    if manifest['id']!=ID or sha(path)!=manifest['files']['features.npz']:
        raise ValueError('Feature manifest mismatch')
    if (sha(Path(__file__))!=a.reviewed_script_sha256 or extractor()[1]!=manifest['extractor_sha256'] or
            manifest['source_sha256'] != {p:sha(ROOT/p) for p in SOURCES}):
        raise ValueError('Reviewed code or extractor mismatch')
    f=_read_z(path); ids=f['event_ids'].astype(str); dates=np.array([x[:10] for x in f['market_et'].astype(str)])
    if len(ids)!=171 or id_hash(ids)!=manifest['ids_sha256']: raise ValueError('Feature IDs changed')
    feature_arrays(f['queries'],f['metadata'],f['masks'],f['values'])
    if (f['base'].shape != (171,6) or not all(np.isfinite(f[k]).all() for k in ('queries','base','metadata','masks','values','past_minutes'))):
        raise ValueError('Nonfinite or malformed feature inputs')
    support=conservative_supports(f['anchor_times'],f['past_minutes'])
    for i,first in enumerate(f['first_union_endpoint_utc_ns']): support[i].add(int(first))
    late=np.flatnonzero(dates>='2018-01-01')
    early=purge(np.flatnonzero(dates<'2018-01-01'),late,support)
    sel=early[dates[early]>='2016-01-01']
    fit=purge(early[dates[early]<'2016-01-01'],sel,support)
    if len(late)!=57 or len(fit)==0 or len(sel)==0: raise ValueError('Invalid purged chronology')
    return manifest,f,dates,fit,sel,early,late


def designs(f, arm):
    common, values = feature_arrays(f['queries'], f['metadata'], f['masks'], f['values'])
    return [np.column_stack([x, values]) if arm == 'parsed' else x for x in common]


def fit_predict_pair(f, y, fit, other, arm, alpha, scale):
    from scripts.run_fed_convex_mae_reference import solve_mae
    x = designs(f, arm); w = instant_weights(f['market_et'][fit]); predictions=[]; certs=[]; params={}
    for j in range(2):
        scaler=StandardScaler().fit(x[j][fit],sample_weight=w)
        train=scaler.transform(x[j][fit]); test=scaler.transform(x[j][other])
        beta,intercept,cert=solve_mae(train,(y[fit,j]-f['base'][fit,(3,5)[j]])/scale,w,alpha)
        if not cert['certified']: raise RuntimeError('Convex certificate failed')
        predictions.append(f['base'][other,(3,5)[j]] + scale*(test@beta+intercept))
        certs.append(cert)
        params.update({f'{j}_mean':scaler.mean_, f'{j}_scale':scaler.scale_,
                       f'{j}_beta':beta, f'{j}_intercept':np.array(intercept)})
    return np.column_stack(predictions),certs,params


def select(a):
    if a.out.exists(): raise FileExistsError(a.out)
    manifest,f,dates,fit,sel,early,late=validate_features(a)
    if sha(a.reader_audit)!=a.reader_audit_sha256: raise ValueError('Reader audit hash mismatch')
    audit=json.loads(a.reader_audit.read_text())
    if (audit.get('backbone_clock')!='decision' or not audit.get('selection_only') or
        audit.get('input_policy')!='model-default-v2' or audit['split_documents']!={'train':171} or
        audit['checkpoint_sha256']!='3423133b4394d31529152db7730a34d7ad0af20e723f0e450eed336d2c80aa9a'):
        raise ValueError('Frozen DEC reader audit mismatch')
    scale=float(audit['correction_scale_bp'])
    if not np.isfinite(scale) or scale<=0: raise ValueError('Invalid inherited target scale')
    target=a.manifest.parent/'early-targets.npz'
    if sha(target)!=manifest['files']['early-targets.npz']: raise ValueError('Early target hash mismatch')
    z=_read_z(target); all_early=np.flatnonzero(dates<'2018-01-01')
    if z['returns'].shape != (len(all_early), 2) or not np.array_equal(z['event_ids'].astype(str),f['event_ids'][all_early].astype(str)):
        raise ValueError('Early target IDs mismatch')
    # Allocate only early labels; late rows stay NaN and are never read here.
    y=np.full((171,2),np.nan); y[all_early]=z['returns']
    if not np.isfinite(y[all_early]).all(): raise ValueError('Invalid early labels')
    w=instant_weights(f['market_et'][sel]); results={}; chosen={}; refits={}; weights={}
    for arm in ARMS:
        base=f['base'][sel][:,[3,5]]
        scores=[(weighted_metrics(y[sel],base,w)['mean_mae_bp'],0.,None)]
        entries={'zero':{'metrics':weighted_metrics(y[sel],base,w),'certificates':[]}}
        for alpha in ALPHAS:
            pred,cert,_=fit_predict_pair(f,y,fit,sel,arm,alpha,scale)
            metric=weighted_metrics(y[sel],pred,w)
            scores.append((metric['mean_mae_bp'],alpha,cert))
            entries[str(alpha)]={'metrics':metric,'certificates':cert}
        # Exact ties select zero first; otherwise the strongest penalty.
        best=min(scores,key=lambda v:(v[0],0 if v[1]==0 else 1,-v[1]))
        chosen[arm]=best[1]; results[arm]=entries
        if best[1]!=0:
            _,cert,params=fit_predict_pair(f,y,early,early,arm,best[1],scale)
            refits[arm]=cert
            weights.update({arm+'_'+key:value for key,value in params.items()})
        else: refits[arm]=[]
    a.out.mkdir(parents=True,mode=0o700,exist_ok=False)
    np.savez_compressed(a.out/'private-frozen-model.npz',**weights)
    write(a.out/'selection.json',dict(id=ID,selected_alpha=chosen,selection=results,refit_certificates=refits,
        split_counts={'fit':len(fit),'selection':len(sel),'refit':len(early),'late':len(late)},
        split_ids_sha256={name:id_hash(f['event_ids'][idx]) for name,idx in [('fit',fit),('selection',sel),('refit',early),('late',late)]},
        correction_scale_bp=scale,manifest_sha256=sha(a.manifest),reader_audit_sha256=sha(a.reader_audit),
        script_sha256=sha(Path(__file__)),model_sha256=sha(a.out/'private-frozen-model.npz'),
        late_labels_opened=False, candidate_alphas=[0.,*ALPHAS]))


def evaluate(a):
    if a.out.exists(): raise FileExistsError(a.out)
    if sha(a.receipt)!=a.receipt_sha256: raise ValueError('Frozen receipt mismatch')
    receipt=json.loads(a.receipt.read_text())
    manifest,f,dates,fit,sel,early,late=validate_features(a)
    model_path=a.receipt.parent/'private-frozen-model.npz'
    if (receipt['id']!=ID or receipt['manifest_sha256']!=sha(a.manifest) or
        receipt['script_sha256']!=sha(Path(__file__)) or receipt['late_labels_opened'] or
        sha(model_path)!=receipt['model_sha256'] or receipt['split_ids_sha256']['late']!=id_hash(f['event_ids'][late])):
        raise ValueError('Frozen model or chronology mismatch')
    model=_read_z(model_path)
    # The late labels are first opened only after all frozen artifacts validate.
    target=a.manifest.parent/'late-targets.npz'
    if sha(target)!=manifest['files']['late-targets.npz']: raise ValueError('Late target hash mismatch')
    z=_read_z(target)
    if (z['returns'].shape != (len(late),2) or not np.isfinite(z['returns']).all() or
            not np.array_equal(z['event_ids'].astype(str),f['event_ids'][late].astype(str))):
        raise ValueError('Late target IDs mismatch')
    y=z['returns']; w=instant_weights(f['market_et'][late]); predictions={}; metrics={}
    for arm in ARMS:
        pred=f['base'][late][:,[3,5]].astype(np.float64)
        if receipt['selected_alpha'][arm]!=0:
            for j,x in enumerate(designs(f,arm)):
                k=arm+'_'+str(j)+'_'
                pred[:,j]+=receipt['correction_scale_bp']*((x[late]-model[k+'mean'])/model[k+'scale']@model[k+'beta']+model[k+'intercept'])
        if not np.isfinite(pred).all(): raise ValueError('Nonfinite predictions')
        predictions[arm]=pred; metrics[arm]=weighted_metrics(y,pred,w)
    from scripts.run_fed_text_information import block_gain
    gain={str(block):block_gain(y,predictions['metadata'],predictions['parsed'],f['market_et'][late],block=block) for block in (5,10)}
    a.out.mkdir(parents=True,mode=0o700,exist_ok=False)
    np.savez_compressed(a.out/'private-paired-predictions.npz',event_ids=f['event_ids'][late],truth=y,weights=w,**predictions)
    write(a.out/'metrics.json',dict(id=ID,metrics=metrics,paired_parsed_gain=gain,selected_alpha=receipt['selected_alpha'],
        frozen_receipt_sha256=sha(a.receipt),late_documents=len(late),validation_or_test_opened=False,
        limitation='Previously exposed late original-training development; not independent confirmation or surprise.'))


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    stage=sub.add_parser('partition')
    for name in ('price-cache','qwen-cache','emb-cache','text-dir','states','out'):
        stage.add_argument('--'+name,type=Path,required=True)
    stage.add_argument('--states-sha256',required=True)
    for name in ('select','evaluate'):
        q=sub.add_parser(name); q.add_argument('--manifest',type=Path,required=True)
        q.add_argument('--reviewed-script-sha256',required=True); q.add_argument('--out',type=Path,required=True)
        if name=='select':
            q.add_argument('--reader-audit',type=Path,required=True); q.add_argument('--reader-audit-sha256',required=True)
        else:
            q.add_argument('--receipt',type=Path,required=True); q.add_argument('--receipt-sha256',required=True)
    args=p.parse_args(); {'partition':partition,'select':select,'evaluate':evaluate}[args.command](args)


if __name__=='__main__': main()
