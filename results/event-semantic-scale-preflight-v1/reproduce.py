import argparse,hashlib,json,math,pathlib,sys
import numpy as np,torch
import torch.nn.functional as F
parser=argparse.ArgumentParser()
parser.add_argument('--private-root',type=pathlib.Path,required=True)
parser.add_argument('--out',type=pathlib.Path,required=True)
args=parser.parse_args()
root=args.private_root
paths={'state':root/'gsf-event-distribution-adaptation-20261201/joint-text/initial-state.pt','event':root/'gsf-event-distribution-adaptation-20261201/inputs/prepared.npz','paragraph':root/'gsf-qwen-paragraph-20261201/train.npz'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
hashes={k:sha(v) for k,v in paths.items()}
assert hashes=={'state':'ee42da3bb8b454cec598cbd561f9c7df7dbfa95c7bedf11df9910e86c69a32d2','event':'b02d173eebce08db22261a6fc7bcc6704d662df345caa88e292baef4ea5abf0b','paragraph':'fb78398992f50e609580c54fdc65b51b9cb0547c60e4705a7e2d75a7a593a7dd'}
s=torch.load(paths['state'],weights_only=True,map_location='cpu')['model']
with np.load(paths['event'],allow_pickle=False) as z:
 ids=z['event_ids'].astype(str); fit=z['fit_indices'].copy(); donors=z['donor_indices'].copy(); ca=z['current_age'].copy(); pa=z['past_age'].copy()
with np.load(paths['paragraph'],allow_pickle=False) as z:
 pids=z['event_ids'].astype(str); offsets=z['doc_offsets'].copy(); vectors=z['chunk_embeddings'][:offsets[-1]].copy()
assert len(fit)==114 and offsets[-1]==5359 and len(pids)==170
lookup={x:i for i,x in enumerate(pids)}
def pos(x):
 f=torch.exp(-math.log(10000.)*torch.arange(0,128,2,dtype=torch.float32)/128)
 v=torch.tensor(x,dtype=torch.float32)[:,None]*f
 return torch.stack((v.sin(),v.cos()),-1).flatten(-2)
def stats(x):return {'coordinate_rms':float(x.square().mean().sqrt()),'mean_token_l2':float(x.norm(dim=-1).mean()),'median_token_l2':float(x.norm(dim=-1).median())}
def component(source):
 vs=[];order=[];age=[]; skipped=0; docs=0
 for i in fit:
  j=i if source==1 else donors[i]
  if j<0 or ids[j] not in lookup: skipped+=1;continue
  pi=lookup[ids[j]];v=vectors[offsets[pi]:offsets[pi+1]]; n=len(v)
  vs.append(v);order.extend(range(n));age.extend([float(ca[i] if source==1 else pa[i])]*n);docs+=1
 v=torch.from_numpy(np.concatenate(vs)); o=F.linear(pos(order),s['order_projection.weight']); a=F.linear(pos(age),s['age_projection.weight']); typ=s['source_embedding.weight'][source].expand(len(v),-1)
 def projection(t):return F.linear(F.linear(t,s['text_projection.0.weight'],s['text_projection.0.bias']),s['text_projection.1.weight'],s['text_projection.1.bias'])
 bias=projection(torch.zeros_like(v)); baseline=bias+typ+o+a
 out={'documents':docs,'skipped':skipped,'tokens':len(v),'input_norm':stats(v),'projection_bias':stats(bias),'source':stats(typ),'order':stats(o),'age':stats(a),'zero_semantic_token':stats(baseline),'scale':{}}
 for scale in (1,32):
  delta=projection(v*scale)-bias; actual=projection(v*scale)+typ+o+a
  out['scale'][str(scale)]={'semantic_delta':stats(delta),'combined_event_token':stats(actual),'semantic_to_zero_token_rms_ratio':float(delta.square().mean().sqrt()/baseline.square().mean().sqrt()),'bf16_final_cast_unchanged_coordinate_fraction':float((actual.to(torch.bfloat16)==baseline.to(torch.bfloat16)).float().mean()),'bf16_final_cast_all_coordinates_unchanged_token_fraction':float((actual.to(torch.bfloat16)==baseline.to(torch.bfloat16)).all(dim=-1).float().mean())}
 return out
with torch.no_grad(): out={'scope':'original 114 fit events; 5359 full paragraph cache; no targets or 149 opened','hashes':hashes,'state_tensor_sha256_as_recorded_in_status':'a41ad2d5e976a319cb8c59c5e5c22e3df899bffb89a9589f65eae6e68b12e72c','method':'CPU FP32 linear projections using stored initial weights, actual source/order/log1p-hours age components; final FP32 sums separately cast to BF16 for rounding proxy only, not H200 autocast kernel. Current and prior chunks use original fixed donor indices; unavailable paragraph donors skipped. Scales affect only semantic input; no model fitted.','current':component(1),'prior':component(2),'torch':torch.__version__}
args.out.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
