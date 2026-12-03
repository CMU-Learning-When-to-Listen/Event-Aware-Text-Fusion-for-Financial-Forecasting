#!/usr/bin/env python3
"""Frozen conditional SPX forward evaluation with a hard outcome-access gate.

Price files are hashed as opaque bytes. Before frozen predictions exist, only
CSV timestamps and the 35 already-completed history rows are parsed as prices;
all future rows remain opaque. Source release-time and bar-close availability
are assumptions, so results are conditional, not independent confirmation.
"""
from __future__ import annotations
import argparse,hashlib,json,math,re,subprocess,sys,time
from datetime import datetime,timedelta
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.run_sep_text_restoration_full import validate_freeze
from scripts.run_semantic_innovation import tensor_state_digest
from scripts.score_volatility_semantics import initial_quantiles
from scripts.run_fed_forward_text_reference import SOURCES as TEXT_SOURCES

ARCHIVE_COMMIT='3216f0bc985ded448b7f0a518143555aa7d183bc'
COHORT_SHA='66dde5642d4a90b59520530943943e8872d12da33e81fc23fa38b9ed14a4d38a'
TEXT_HEAD_SHA='45dfc8a895a0a8560ed30378e37ab1bbd005106d3f01f32dd98a93c1b7494a75'
TEXT_SOURCE_SHA='f0e8a59ee69268e9076a8c942a7a440750c9552c4860103acff31b56a8401efa'
CLOCK_SHA='f8c72af8521bb560dd0e2d3e2f7a27c1e9dc875825a24079bc5781c6f7b657b6'
TREE_SHA='647f90838753d5b068655a7fc7ee4a68fa58aed89dd1ae109f1aa05da3897939'
SEP_FREEZE_SHA='2859a745dd285e17b86dd469de701dfd66141f3c1370704fb3570a39680a89d3'
V1_FREEZE_SHA='a523b9108552e9136b3078caa8e60f1fd9419020d2e8ae7292fd682f940dc87e'
BASELINES_SHA='a15e1df6d1391aa5bfaebc96a55505bbe457832b8486b029cd3d94f84e820e12'
TEXT_INIT='573df5f0d7e74ac2f5f47675f56fd2de188770759b1385ff3ba4401b0bdf42ec'
EVENTS=(('min_20260429','2026-05-20','cb113b53eff323bc879a4d8a6e41b2db742c79fa'),('stmt_20260617a','2026-06-17','3c78e1ce86099013b3553a9aa83e782978f8b527'),('min_20260617','2026-07-08','a68b1b1d9b1cb191366b702bc35b336532767b03'),('stmt_20260729a','2026-07-29','da68dcb5d0f46c1dfadf10e7cbec9ffe626565d7'),('min_20260729','2026-08-19','b1c8c2ccc077b602e6c25ed8a7415afda43735da'),('stmt_20260916a','2026-09-16','d4b8a3df7a1f3b6374aef1a8c8da813343e22b11'),('min_20260916','2026-10-07','5458a167530a78830c67ddda338b9892fc723313'),('stmt_20261028a','2026-10-28','f101b45212c007f6eaa14c3f95416455183e0afa'))
HISTORY=tuple((datetime(2000,1,1,11,10)+timedelta(minutes=5*i)).strftime('%H:%M') for i in range(35))
FUTURE=tuple((datetime(2000,1,1,14,5)+timedelta(minutes=5*i)).strftime('%H:%M') for i in range(6))
FIELDS=('open','high','low','close')
SOURCES=('scripts/conditional_spx_forward.py','scripts/run_sep_text_restoration_full.py','scripts/prepare_volatility_development_paragraphs.py','scripts/run_semantic_innovation.py','scripts/score_volatility_semantics.py','model/volatility_innovation.py','model/event_distribution_fusion.py','model/prediction_token_transformer.py')
SOURCES=tuple(dict.fromkeys((*SOURCES,*TEXT_SOURCES)))

def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def verify_blob(path,expected_sha256,expected_git):
 size=path.stat().st_size;sha=hashlib.sha256();git=hashlib.sha1(f'blob {size}\0'.encode())
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):sha.update(b);git.update(b)
 if sha.hexdigest()!=expected_sha256 or git.hexdigest()!=expected_git:raise ValueError('source bytes differ from locked file and Git blob')
def write_new(path,data):
 with path.open('x') as f:json.dump(data,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def pin(path,sha):
 if not isinstance(sha,str) or not re.fullmatch('[0-9a-f]{64}',sha) or digest(path)!=sha:raise ValueError('digest mismatch')
def sources(commit):
 if not re.fullmatch('[0-9a-f]{40}',commit) or subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()!=commit:raise ValueError('source commit mismatch')
 result={}
 for path in SOURCES:
  value=hashlib.sha256(subprocess.check_output(['git','-C',str(ROOT),'show',commit+':'+path])).hexdigest()
  if value!=digest(ROOT/path):raise ValueError('uncommitted source '+path)
  result[path]=value
 return result

def timestamp_rows(path):
 """Inspect only the first time field of each raw record; other bytes opaque."""
 rows={};order=[]
 with path.open('rb') as f:
  if f.readline().strip()!=b'time,open,high,low,close':raise ValueError('unexpected archive CSV header')
  for line in f:
   first,sep,opaque=line.partition(b',')
   if not sep or not re.fullmatch(rb'(?:[01]\d|2[0-3]):[0-5]\d',first):raise ValueError('bad time field')
   stamp=first.decode('ascii')
   if stamp in rows:raise ValueError('duplicate timestamp')
   rows[stamp]=opaque;order.append(stamp)
 if order!=sorted(order):raise ValueError('timestamps not ordered')
 if not set(HISTORY+FUTURE)<=set(rows):raise ValueError('missing required five-minute interval')
 return rows

def parse_ohlc(fields):
 if len(fields)!=4:raise ValueError('malformed OHLC')
 v=np.array([float(x) for x in fields],dtype=np.float64)
 if not np.isfinite(v).all() or (v<=0).any() or v[1]<max(v[0],v[3],v[2]) or v[2]>min(v[0],v[3],v[1]):raise ValueError('invalid OHLC ordering or value')
 return v

def history_from_rows(rows):
 vals=[]
 for stamp in HISTORY:
  fields=rows[stamp].strip().split(b',')
  if len(fields)!=4:raise ValueError('malformed history OHLC')
  v=parse_ohlc(fields)
  vals.append(v)
 observed=np.asarray(vals);anchor=float(observed[-1,3]);history=(10000*np.log(observed/anchor)).T.astype(np.float32)
 return history,np.arange(-170,1,5,dtype=np.float32),anchor

def target_from_rows(rows,anchor):
 """Only call after the independently verified frozen-prediction marker."""
 out=[]
 for stamp in FUTURE:
  fields=rows[stamp].strip().split(b',')
  close=float(parse_ohlc(fields)[3])
  out.append(10000*math.log(close/anchor))
 return np.asarray(out,dtype=np.float64)

def verify_cohort(path,sha,clock,clock_sha):
 pin(path,sha);pin(clock,clock_sha);c=json.loads(path.read_text());v=json.loads(clock.read_text())
 if (sha!=COHORT_SHA or c.get('schema')!='spx-forward-cohort-v1' or c.get('status')!='frozen' or c.get('archive_commit')!=ARCHIVE_COMMIT or c.get('metadata_tree_sha256')!=TREE_SHA or c.get('clock_receipt_sha256')!=clock_sha or c.get('candidate_price_values_parsed') is not False or c.get('candidate_outcomes_opened') is not False or c.get('independent_confirmation_claim_permitted') is not False):raise ValueError('cohort contract mismatch')
 if (clock_sha!=CLOCK_SHA or v.get('schema')!='free-spx-clock-preflight-v1' or v.get('archive_commit')!=ARCHIVE_COMMIT or v.get('preflight_date')!='2026-11-18' or v.get('date_already_outcome_exposed') is not True or v.get('candidate_outcomes_opened') is not False or v.get('header')!=['time','open','high','low','close'] or v.get('delimiter')!=',' or v.get('time_column_index')!=0 or v.get('time_format')!='%H:%M' or v.get('timezone')!='America/New_York' or v.get('timestamp_semantics')!='bar_start' or v.get('paired_1m_aggregation_windows')!=78 or v.get('max_abs_ohlc_difference_index_points')!=[0.,0.,0.,0.] or v.get('closing_print_1600_excluded_as_5min_bar') is not True or v.get('history_closed_end_offsets_minutes_from_decision')!=[-170,0] or v.get('future_raw_bar_start_offsets_minutes_from_decision')!=[0,5,10,15,20,25]):raise ValueError('clock receipt mismatch')
 events=c['events']
 if len(events)!=8:raise ValueError('eight fixed events required')
 for row,(event,date,blob) in zip(events,EVENTS):
  if row.get('event_id')!=event or row.get('release_et')!=date+'T14:00:00-04:00' or row.get('path')!='spx-5m/'+date+'.csv' or row.get('blob_sha')!=blob or row.get('decision_et')!=date+'T14:05:00-04:00' or row.get('required_support_complete') is not True or row.get('event_type')!=('fomc_minutes' if event.startswith('min_') else 'fomc_statement') or not re.fullmatch('[0-9a-f]{64}',row.get('sha256','')):raise ValueError('fixed event metadata differs')
 return c

def verify_zero_heads(metadata,text):
 for key in ('location.weight','location.bias','width.weight','width.bias'):
  if torch.count_nonzero(metadata[key]).item():raise ValueError('metadata head is not zero')
 for key in ('location.weight','width.weight'):
  if torch.count_nonzero(text[key]).item():raise ValueError('text head is not zero')

def checked_models(path,event_audit):
 pin(path,SEP_FREEZE_SHA);f,base,text=validate_freeze(path,SEP_FREEZE_SHA,event_audit)
 if any(digest(ROOT/k)!=f['source_sha256'][k] for k in ('model/volatility_innovation.py','model/event_distribution_fusion.py','model/prediction_token_transformer.py')):raise ValueError('model source differs from frozen training')
 if f['original_v1_freeze_sha256']!=V1_FREEZE_SHA or f['selected_passes']!=0 or f['text_final_tensor_sha256']!=TEXT_INIT or tensor_state_digest(text['model'])!=TEXT_INIT:raise ValueError('SEP zero-head freeze mismatch')
 v1root=(path.parent/f['original_v1_freeze_path']).resolve().parent;states={}
 for name in ('GlobalPrice','LocalPrice','Metadata'):
  component=base['components'][name];ck=torch.load(v1root/component['checkpoint_path'],map_location='cpu',weights_only=False)
  if tensor_state_digest(ck['model'])!=component['selected_tensor_sha256'] or ck['epoch']!=component['selected_epoch']:raise ValueError('reference state mismatch')
  states[name]=ck['model']
 verify_zero_heads(states['Metadata'],text['model'])
 return base,states

def checked_text_reference(path,path_sha,receipt,receipt_sha,cohort_sha,commit,source):
 pin(path,path_sha);pin(receipt,receipt_sha);r=json.loads(receipt.read_text())
 if (r.get('schema')!='spx-forward-text-reference-v1' or r.get('status')!='frozen' or r.get('cohort_sha256')!=cohort_sha or r.get('heads_sha256')!=TEXT_HEAD_SHA or r.get('predictions_sha256')!=path_sha or r.get('source_text_sha256')!=TEXT_SOURCE_SHA or r.get('code_commit')!=commit or r.get('market_outcomes_opened') is not False or r.get('model_revision')!='97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3' or r.get('input_policy')!='model-default-v2' or r.get('source_sha256')!={k:source[k] for k in TEXT_SOURCES}):raise ValueError('frozen no-price reference mismatch')
 model=json.loads((ROOT/'experiments/fed-qwen-model-default-v2/train-cache.json').read_text())
 if r.get('model_files_sha256')!=model['model_files_sha256']:raise ValueError('reference encoder snapshot mismatch')
 with np.load(path,allow_pickle=False) as z:
  if set(z.files)!={'event_ids','horizons_minutes','predictions','metadata_predictions'}:raise ValueError('no-price reference fields mismatch')
  d={k:z[k] for k in z.files}
 if list(d['event_ids'].astype(str))!=[x[0] for x in EVENTS] or not np.array_equal(d['horizons_minutes'],[20,30]) or any(d[k].shape!=(8,2) or not np.isfinite(d[k]).all() for k in ('predictions','metadata_predictions')):raise ValueError('no-price reference cohort mismatch')
 return d

def prepare(a):
 source=sources(a.code_commit);cohort=verify_cohort(a.cohort,a.cohort_sha256,a.clock_receipt,a.clock_sha256);checked_models(a.sep_freeze,a.event_audit);checked_text_reference(a.text_predictions,a.text_predictions_sha256,a.text_receipt,a.text_receipt_sha256,a.cohort_sha256,a.code_commit,source)
 if a.out.exists():raise FileExistsError('feature directory exists')
 histories=[];minutes=[];anchors=[]
 for row in cohort['events']:
  p=a.price_dir/row['path'];verify_blob(p,row['sha256'],row['blob_sha']);h,t,anchor=history_from_rows(timestamp_rows(p));histories.append(h);minutes.append(t);anchors.append(anchor)
 a.out.mkdir(parents=True,exist_ok=False);np.savez_compressed(a.out/'features.npz',history=np.stack(histories),minutes=np.stack(minutes),anchor_close=np.asarray(anchors,dtype=np.float64),event_ids=np.asarray([x['event_id'] for x in cohort['events']]),release_instants=np.asarray([x['release_et'] for x in cohort['events']]))
 write_new(a.out/'audit.json',{'schema':'spx-forward-features-v1','status':'complete','cohort_sha256':a.cohort_sha256,'clock_receipt_sha256':a.clock_sha256,'sep_freeze_sha256':SEP_FREEZE_SHA,'event_audit_sha256':digest(a.event_audit),'features_sha256':digest(a.out/'features.npz'),'source_sha256':source,'code_commit':a.code_commit,'events':8,'history_rows':35,'history_raw_starts':[HISTORY[0],HISTORY[-1]],'target_raw_starts_timestamps_only_checked':list(FUTURE),'target_prices_parsed':False,'text_reference_predictions_sha256':a.text_predictions_sha256,'text_reference_receipt_sha256':a.text_receipt_sha256,'limitations':'Historical public bytes and bar-close availability not independently certified; raw-price archive rounded to cents.'})

def predict(a):
 from model.volatility_innovation import VolatilityPriceTransformer
 source=sources(a.code_commit);base,states=checked_models(a.sep_freeze,a.event_audit);pin(a.features,a.features_sha256);pin(a.audit,a.audit_sha256);audit=json.loads(a.audit.read_text())
 if audit.get('schema')!='spx-forward-features-v1' or audit.get('status')!='complete' or audit.get('features_sha256')!=a.features_sha256 or audit.get('sep_freeze_sha256')!=SEP_FREEZE_SHA or audit.get('code_commit')!=a.code_commit or audit.get('source_sha256')!=source or audit.get('target_prices_parsed') is not False:raise ValueError('feature audit mismatch')
 with np.load(a.features,allow_pickle=False) as z:
  if set(z.files)!={'history','minutes','anchor_close','event_ids','release_instants'}:raise ValueError('feature fields mismatch')
  d={k:z[k] for k in z.files}
 if d['history'].shape!=(8,4,35) or d['minutes'].shape!=(8,35) or d['anchor_close'].shape!=(8,) or any(not np.isfinite(d[k]).all() for k in ('history','minutes','anchor_close')):raise ValueError('feature shape/finite mismatch')
 textref=checked_text_reference(a.text_predictions,a.text_predictions_sha256,a.text_receipt,a.text_receipt_sha256,audit['cohort_sha256'],a.code_commit,source)
 if audit['text_reference_predictions_sha256']!=a.text_predictions_sha256 or audit['text_reference_receipt_sha256']!=a.text_receipt_sha256:raise ValueError('text reference changed after feature preparation')
 if torch.cuda.device_count()!=1 or 'H200' not in torch.cuda.get_device_name(0) or not torch.cuda.is_bf16_supported(including_emulation=False):raise ValueError('one native BF16 H200 required')
 device=torch.device('cuda');output={'event_ids':d['event_ids'],'release_instants':d['release_instants'],'TextOnly':textref['predictions'],'NoPriceMetadata':textref['metadata_predictions']}
 with torch.inference_mode():
  for name,mode in (('GlobalPrice','global'),('LocalPrice','local')):
   model=VolatilityPriceTransformer(base['calibration'],mode=mode);model.load_state_dict(states[name]);model=model.to(device).eval()
   x=torch.as_tensor(d['history'],device=device);t=torch.as_tensor(d['minutes'],device=device)
   with torch.autocast('cuda',dtype=torch.bfloat16):r=model(x,t)
   output[name]=r['median'].float().cpu().numpy();output[name+'_quantiles']=r['quantiles'].float().cpu().numpy()
   zero,q=initial_quantiles(base['calibration'],mode,r['scale_ratio']);output[name.replace('Price','Initial')]=zero.cpu().numpy();output[name.replace('Price','Initial')+'_quantiles']=q.cpu().numpy()
   if not np.isfinite(output[name]).all() or not np.isfinite(output[name+'_quantiles']).all() or (np.diff(output[name+'_quantiles'],axis=-1)<0).any():raise ValueError('invalid forecast')
 # This is an algebraic reduction, not an execution of the text model.
 for name in ('Metadata','Text','TextRemoved','TextPastOnly'):
  output[name]=output['LocalPrice'].copy();output[name+'_quantiles']=output['LocalPrice_quantiles'].copy()
 if a.out.exists():raise FileExistsError('prediction directory exists')
 a.out.mkdir(parents=True,exist_ok=False);np.savez_compressed(a.out/'predictions.npz',**output)
 write_new(a.out/'receipt.json',{'schema':'spx-forward-predictions-v1','status':'frozen','cohort_sha256':audit['cohort_sha256'],'features_sha256':a.features_sha256,'feature_audit_sha256':a.audit_sha256,'sep_freeze_sha256':SEP_FREEZE_SHA,'prediction_sha256':digest(a.out/'predictions.npz'),'code_commit':a.code_commit,'source_sha256':source,'zero_head_tensors_verified':True,'text_reference_predictions_sha256':a.text_predictions_sha256,'text_reference_receipt_sha256':a.text_receipt_sha256,'functional_reduction':'For finite valid full-pipeline inputs, Metadata/Text/removed/past reduce algebraically to LocalPrice; text model was not run.','target_prices_parsed':False,'independent_confirmation':False})

def bootstrap5(values):
 values=np.asarray(values,dtype=np.float64);n=len(values)
 if n!=8:raise ValueError('fixed cohort requires eight dates')
 rng=np.random.default_rng(23);out=[];gain=float(values.mean())
 for _ in range(5000):
  starts=rng.integers(0,n,size=int(np.ceil(n/5)));idx=((starts[:,None]+np.arange(5))%n).ravel()[:n];out.append(values[idx].mean())
 q=np.quantile(out,[.025,.975]);ci=[float(2*gain-q[1]),float(2*gain-q[0])]
 return {'gain_bp':gain,'ci95_bp':ci,'method':'paired circular basic','seed':23,'block_dates':5,'resamples':5000,'exploratory_only':True,'leave_one_date_out_gain_bp':[float(np.delete(values,i).mean()) for i in range(n)],'leave_one_date_out_gain_range_bp':[float(np.delete(values,i).mean()) for i in (int(np.argmax(values)),int(np.argmin(values)))],'first_four_dates_gain_bp':float(values[:4].mean()),'last_four_dates_gain_bp':float(values[4:].mean()),'gain_bp_by_event_type':{'minutes':float(values[[0,2,4,6]].mean()),'statements':float(values[[1,3,5,7]].mean())}}

def score(a):
 source=sources(a.code_commit);c=verify_cohort(a.cohort,a.cohort_sha256,a.clock_receipt,a.clock_sha256);pin(a.features,a.features_sha256);pin(a.audit,a.audit_sha256);pin(a.predictions,a.predictions_sha256);pin(a.receipt,a.receipt_sha256);r=json.loads(a.receipt.read_text());audit=json.loads(a.audit.read_text())
 textref=checked_text_reference(a.text_predictions,a.text_predictions_sha256,a.text_receipt,a.text_receipt_sha256,a.cohort_sha256,a.code_commit,source)
 if audit.get('schema')!='spx-forward-features-v1' or audit.get('status')!='complete' or audit.get('features_sha256')!=a.features_sha256 or audit.get('cohort_sha256')!=a.cohort_sha256 or audit.get('clock_receipt_sha256')!=a.clock_sha256 or audit.get('code_commit')!=a.code_commit or audit.get('source_sha256')!=source or audit.get('target_prices_parsed') is not False or audit.get('text_reference_predictions_sha256')!=a.text_predictions_sha256 or audit.get('text_reference_receipt_sha256')!=a.text_receipt_sha256:raise ValueError('feature/source freeze mismatch')
 if (r.get('schema')!='spx-forward-predictions-v1' or r.get('status')!='frozen' or r.get('prediction_sha256')!=a.predictions_sha256 or r.get('features_sha256')!=a.features_sha256 or r.get('cohort_sha256')!=a.cohort_sha256 or r.get('sep_freeze_sha256')!=SEP_FREEZE_SHA or r.get('code_commit')!=a.code_commit or r.get('source_sha256')!=source or r.get('target_prices_parsed') is not False or r.get('zero_head_tensors_verified') is not True or r.get('feature_audit_sha256')!=a.audit_sha256 or r.get('text_reference_predictions_sha256')!=a.text_predictions_sha256 or r.get('text_reference_receipt_sha256')!=a.text_receipt_sha256):raise ValueError('prediction freeze invalid')
 with np.load(a.features,allow_pickle=False) as z:features={k:z[k] for k in z.files}
 with np.load(a.predictions,allow_pickle=False) as z:pred={k:z[k] for k in z.files}
 expected=[x['event_id'] for x in c['events']]
 if list(features['event_ids'].astype(str))!=expected or not np.array_equal(features['event_ids'],pred['event_ids']) or not np.array_equal(features['release_instants'],pred['release_instants']):raise ValueError('prediction cohort differs')
 if not np.array_equal(pred['TextOnly'],textref['predictions']) or not np.array_equal(pred['NoPriceMetadata'],textref['metadata_predictions']):raise ValueError('no-price forecast freeze mismatch')
 for name in ('Metadata','Text','TextRemoved','TextPastOnly'):
  if not np.array_equal(pred[name],pred['LocalPrice']) or not np.array_equal(pred[name+'_quantiles'],pred['LocalPrice_quantiles']):raise ValueError('zero-head equality mismatch')
 for name in ('GlobalPrice','LocalPrice','GlobalInitial','LocalInitial','Metadata','Text','TextRemoved','TextPastOnly'):
  if pred[name].shape!=(8,6) or pred[name+'_quantiles'].shape!=(8,6,3) or not np.isfinite(pred[name]).all() or not np.isfinite(pred[name+'_quantiles']).all() or (np.diff(pred[name+'_quantiles'],axis=-1)<0).any() or not np.array_equal(pred[name+'_quantiles'][:,:,1],pred[name]):raise ValueError('invalid frozen forecast')
 pin(ROOT/'results/volatility-semantic-innovation-v1/metrics.json',BASELINES_SHA)
 for row in c['events']:verify_blob(a.price_dir/row['path'],row['sha256'],row['blob_sha'])

 if a.out.exists():raise FileExistsError('score output exists')
 # Exclusive marker is committed before opening future outcome fields.
 marker=a.out.parent/'conditional-spx-score-started.json';write_new(marker,{'status':'started','prediction_receipt_sha256':a.receipt_sha256,'cohort_sha256':a.cohort_sha256})
 y=[]
 for i,row in enumerate(c['events']):
  path=a.price_dir/row['path'];verify_blob(path,row['sha256'],row['blob_sha']);y.append(target_from_rows(timestamp_rows(path),float(features['anchor_close'][i])))
 y=np.stack(y)
 baselines=json.loads((ROOT/'results/volatility-semantic-innovation-v1/metrics.json').read_text())['constants_train_only_bp'];metrics={};errors={}
 for name in ('GlobalPrice','LocalPrice','Metadata','Text','TextRemoved','TextPastOnly','GlobalInitial','LocalInitial',*baselines):
  p=pred[name] if name in pred else np.broadcast_to(np.asarray(baselines[name]),y.shape);e=np.abs(y-p);h=e.mean(axis=0);errors[name]=e[:,[3,5]].mean(axis=1);metrics[name]={'mae_20_30_bp':float(h[[3,5]].mean()),'mae_all6_bp':float(h.mean()),'mae_by_horizon_bp':{str((i+1)*5):float(x) for i,x in enumerate(h)}}
 for name in ('TextOnly','NoPriceMetadata'):
  p=pred[name]
  if p.shape!=(8,2) or not np.isfinite(p).all():raise ValueError('invalid frozen no-price forecast')
  e=np.abs(y[:,[3,5]]-p);errors[name]=e.mean(axis=1);h=e.mean(axis=0);metrics[name]={'mae_20_30_bp':float(h.mean()),'mae_by_horizon_bp':{'20':float(h[0]),'30':float(h[1])},'mae_all6_bp':None}
 # Fixed document type subsets are descriptive only, never selection criteria.
 for name in metrics:
  metrics[name]['mae_20_30_bp_by_event_type']={'minutes':float(errors[name][[0,2,4,6]].mean()),'statements':float(errors[name][[1,3,5,7]].mean())}
 comparisons={}
 for candidate,reference in (('Text','Metadata'),('LocalPrice','GlobalPrice'),('LocalPrice','LocalInitial'),('LocalPrice','Persistence'),('LocalPrice','FullPriceMedian'),('LocalPrice','EventWeightedMedian'),('TextOnly','NoPriceMetadata')):comparisons[candidate+'_vs_'+reference]=bootstrap5(errors[reference]-errors[candidate])
 a.out.mkdir(parents=True,exist_ok=False);np.savez_compressed(a.out/'private-scored.npz',truth=y,**pred)
 write_new(a.out/'metrics.json',{'schema':'spx-conditional-forward-metrics-v1','status':'complete','events':8,'dates':8,'metrics':metrics,'paired_gain':comparisons,'confirmation_positive_eligible':False,'predeclared_positive_rule':{'absolute_gain_bp_at_least':0.2,'relative_gain_at_least':0.01,'required_both_blocks':[5,10],'not_evaluable':'ten-date block cannot be computed with eight dates'},'ten_date_block':'ineligible: declared block length 10 >= 8 unique dates; no confirmation-positive conclusion','primary_text_equals_metadata':True,'text_only_reference':'frozen corrected full-text-plus-metadata no-price Ridge; text bytes assumed historically available, not certified' ,'functional_reduction':'Metadata/Text/removed/past copied from verified zero-head LocalPrice, not separate text executions','source_assumptions':'archive bar-start interpretation, source accuracy and bar-close availability are assumptions; text bytes not certified at historical release','interpretation':'Conditional forward check, not independent confirmation or evidence of trading profitability.','prediction_receipt_sha256':a.receipt_sha256,'private_scored_sha256':digest(a.out/'private-scored.npz')})

def main():
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='stage',required=True)
 for name in ('prepare','predict','score'):
  q=sub.add_parser(name);q.add_argument('--out',type=Path,required=True);q.add_argument('--code-commit',required=True)
  if name in ('prepare','score'):
   for k in ('cohort','clock-receipt','price-dir'):q.add_argument('--'+k,type=Path,required=True)
   for k in ('cohort-sha256','clock-sha256'):q.add_argument('--'+k,required=True)
  if name in ('prepare','predict'):
   for k in ('sep-freeze','event-audit','text-predictions','text-receipt'):q.add_argument('--'+k,type=Path,required=True)
   for k in ('text-predictions-sha256','text-receipt-sha256'):q.add_argument('--'+k,required=True)
  if name=='predict':
   for k in ('features','audit'):q.add_argument('--'+k,type=Path,required=True)
   for k in ('features-sha256','audit-sha256'):q.add_argument('--'+k,required=True)
  if name=='score':
   for k in ('features','audit','predictions','receipt','text-predictions','text-receipt'):q.add_argument('--'+k,type=Path,required=True)
   for k in ('features-sha256','audit-sha256','predictions-sha256','receipt-sha256','text-predictions-sha256','text-receipt-sha256'):q.add_argument('--'+k,required=True)
 a=p.parse_args();return {'prepare':prepare,'predict':predict,'score':score}[a.stage](a)
if __name__=='__main__':main()
