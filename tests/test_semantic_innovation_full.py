"""Synthetic full-refit schedule and freeze-chain tests; no market fitting."""
import json,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import torch
from scripts.run_semantic_innovation_full import lr_factor,inside,freeze,RECIPE,FULL_SHA,sha,tensor_state_digest

class FullInnovationTest(unittest.TestCase):
 def test_schedule_is_fractional_pass_with_no_rebound(self):
  self.assertAlmostEqual(lr_factor(1),1/30);self.assertEqual(lr_factor(30),1.)
  self.assertAlmostEqual(lr_factor(1200),.01);self.assertLess(lr_factor(1199),lr_factor(600))
  with self.assertRaises(ValueError):lr_factor(1201)
 def test_inside_rejects_escape(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);self.assertEqual(inside(root,root/'m'/'state.pt'),'m/state.pt')
   with self.assertRaises(ValueError):inside(root,root.parent/'elsewhere.pt')
 def test_freeze_four_components_zero_pass_and_breaks_cross_link(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);cal={'value':'calibration'};scaler={'weighted_all_training':True};src={'unit':'source'};commit='a'*40
   paths={};statuses={};price_ident_source={name:sha(Path(__file__).resolve().parents[1]/name) for name in ('model/volatility_innovation.py','model/event_distribution_fusion.py','model/prediction_token_transformer.py')}
   for mode in ('global','local'):
    d=root/mode;d.mkdir();tensor={'p':torch.tensor([1. if mode=='global' else 2.])};digest=tensor_state_digest(tensor)
    identity={'scope':'full','mode':mode,'cache_manifest_sha256':FULL_SHA,'initial_parameter_sha256':'shared','source_sha256':price_ident_source}
    state={'identity':identity,'calibration':cal,'model':tensor,'best_model':tensor,'epoch':5};cp=d/'epoch-last.pt';torch.save(state,cp)
    st={'status':'complete','scope':'full','mode':mode,'checkpoint_sha256':sha(cp),'selected_checkpoint_reloaded':True,'completed_epoch':5,'best_epoch':5,'selected_tensor_sha256':digest};sp=d/'status.json';sp.write_text(json.dumps(st));paths[mode]=cp;statuses[mode]=sp
   for stage in ('metadata','text'):
    d=root/stage;d.mkdir();tensor={'h':torch.tensor([3. if stage=='metadata' else 4.])};digest=tensor_state_digest(tensor)
    identity={'stage':stage,'event_pack_sha256':'pack','event_audit_sha256':'audit','price_checkpoint_sha256':sha(paths['local']),
       'selected_passes':0,'no_development_selection':True,'later_development_or_test_opened':False,'recipe':RECIPE,'calibration':cal,
       'metadata_scaler':scaler,'source_sha256':src,'code_commit':commit,'metadata_checkpoint_sha256':sha(paths['metadata']) if stage=='text' else None}
    state={'identity':identity,'epoch':0,'updates':0,'model':tensor};cp=d/'final.pt';torch.save(state,cp)
    st={'status':'complete','stage':stage,'checkpoint_sha256':sha(cp),'selected_checkpoint_reloaded':True,'completed_epoch':0,'updates':0,'final_tensor_sha256':digest};sp=d/'status.json';sp.write_text(json.dumps(st));paths[stage]=cp;statuses[stage]=sp
   a=types.SimpleNamespace(campaign_root=root,out=root/'freeze.json',event_pack=root/'events.npz',event_audit=root/'audit.json',event_pack_sha256='pack',event_audit_sha256='audit',code_commit=commit,
     global_checkpoint=paths['global'],global_status=statuses['global'],local_checkpoint=paths['local'],local_status=statuses['local'],metadata_checkpoint=paths['metadata'],metadata_status=statuses['metadata'],text_checkpoint=paths['text'],text_status=statuses['text'])
   with patch('scripts.run_semantic_innovation_full.committed_sources',return_value=src),patch('scripts.run_semantic_innovation_full.load_full_events',return_value=({}, {'metadata_scaler':scaler})):
    freeze(a);f=json.loads(a.out.read_text());self.assertEqual(f['status'],'complete');self.assertEqual(f['components']['Metadata']['selected_epoch'],0)
    self.assertEqual(f['components']['Text']['checkpoint_path'],'text/final.pt')
    a.out=root/'second.json';bad=torch.load(paths['text'],weights_only=False);bad['identity']['metadata_checkpoint_sha256']='bad';torch.save(bad,paths['text'])
    st=json.loads(statuses['text'].read_text());st['checkpoint_sha256']=sha(paths['text']);statuses['text'].write_text(json.dumps(st))
    with self.assertRaises(ValueError):freeze(a)

if __name__=='__main__':unittest.main()
