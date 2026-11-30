#!/usr/bin/env python3
"""Execute the fixed price campaign, archive its evidence, and return for teardown.

The calling notebook must disconnect its own runtime in a finally block. This
script never opens original validation/test prices or changes the candidate set.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import zipfile

STARTED = time.monotonic()
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--input-zip', type=Path, required=True)
    p.add_argument('--code-commit', required=True)
    p.add_argument('--budget-seconds', type=float, required=True)
    p.add_argument('--campaign', default='gsf-colab-20261130-l4-v1')
    args = p.parse_args()
    if not 600 < args.budget_seconds <= 28800:
        p.error('remaining budget must be between 600 and 28800 seconds')
    deadline = STARTED + args.budget_seconds
    import wandb
    import numpy as np
    import torch
    from scripts import prepare_calendar_optimization_inputs as cache
    from scripts import run_calendar_optimization as screen
    from scripts.run_calendar_optimization_fresh import load_cached_inputs
    from model.prediction_token_transformer import PredictionTokenTransformer

    receipt = json.loads((args.work/'connection/receipt.json').read_text())
    if not receipt['roundtrip_verified'] or receipt['visibility'] != 'private':
        raise RuntimeError('Verified private tracking receipt required')
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Single native BF16 GPU required')
    actual_commit = subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'], text=True).strip()
    if actual_commit != args.code_commit:
        raise RuntimeError('Source commit mismatch')
    os.environ['WANDB_ENTITY'] = receipt['entity']
    os.environ['WANDB_PROJECT'] = receipt['project']
    session = wandb.init(entity=receipt['entity'], project=receipt['project'],
        id=hashlib.sha256((args.campaign+'-session').encode()).hexdigest()[:24],
        resume='allow', group=args.campaign, job_type='session', save_code=False,
        config={'code_commit':actual_commit, 'wall_budget_seconds':args.budget_seconds,
                'architecture':'none+Transformer128x4~none~none', 'recipes':list(screen.RECIPES)})
    state = {'campaign':args.campaign, 'code_commit':actual_commit, 'stage':'input',
             'status':'running', 'session_url':session.url, 'market_test_scored':False}
    public_files = []

    def command(parts, seconds):
        child = subprocess.Popen([sys.executable, *map(str, parts)], cwd=ROOT, start_new_session=True)
        try:
            code = child.wait(timeout=max(1, min(seconds, deadline-time.monotonic()-120)))
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGTERM)
            try: child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL); child.wait()
            raise RuntimeError('Session stage exceeded remaining wall budget')
        if code: raise RuntimeError('Session stage failed with exit code '+str(code))

    try:
        if cache.sha(args.input_zip) != 'ae2545b08d40712824dcabc8301a54fb62245eb49bf609ca81d71bfa80efbc38':
            raise RuntimeError('Input ZIP checksum mismatch')
        inputs = args.work/'inputs'; inputs.mkdir(exist_ok=False)
        with zipfile.ZipFile(args.input_zip) as z:
            if set(z.namelist()) != {'SP500.csv','input-manifest.json'}:
                raise RuntimeError('Unexpected input archive members')
            for name in z.namelist():
                with (inputs/name).open('xb') as f: f.write(z.read(name))
        prices = inputs/'SP500.csv'
        if cache.sha(prices) != cache.PRICE_SHA256:
            raise RuntimeError('Price checksum mismatch')
        state['stage'] = 'native-cache'
        cache_dir = args.work/'native-cache'
        command([ROOT/'scripts/prepare_calendar_optimization_inputs.py','prepare','--prices',prices,'--out',cache_dir], 1200)
        pin = cache.sha(cache_dir/'manifest.json')
        folds, _, manifest = load_cached_inputs(cache_dir, pin)
        state['cache_sha256'] = pin
        state['environment'] = manifest['environment']
        state['windows'] = {k:len(v.history) for k,v in folds.items()}
        public_files.append(cache_dir/'manifest.json')

        state['stage'] = 'gpu-smoke'
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        m = PredictionTokenTransformer(depth=4,dropout=.1).cuda()
        opt = torch.optim.AdamW(m.parameters(),lr=3e-4,fused=True)
        n = screen.MICROBATCH
        x = torch.as_tensor((folds['fit'].history[:n]/manifest['scales']['input']).astype(np.float32),device='cuda')
        t = torch.as_tensor(folds['fit'].past_minutes[:n],device='cuda')
        y = torch.as_tensor((folds['fit'].returns[:n]/np.asarray(manifest['scales']['targets'])).astype(np.float32),device='cuda')
        torch.cuda.reset_peak_memory_stats()
        smoke = []
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred = m(x,t); loss = screen.training_objective(pred,y,manifest['scales']['targets'],'smooth')
            loss.backward()
            if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()):
                raise RuntimeError('Missing or nonfinite smoke gradients')
            norm = torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
            if not torch.isfinite(loss) or not torch.isfinite(norm) or norm <= 0:
                raise RuntimeError('Invalid smoke loss or gradient')
            opt.step(); smoke.append({'loss':float(loss),'gradient_norm':float(norm)})
        m.eval()
        with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16): before = m(x[:16],t[:16]).clone()
        smoke_path=args.work/'smoke-checkpoint.pt'
        torch.save({'weights':m.state_dict(),'optimizer':opt.state_dict()},smoke_path)
        loaded=torch.load(smoke_path,weights_only=False)
        m.load_state_dict(loaded['weights']); opt.load_state_dict(loaded['optimizer'])
        with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16): after=m(x[:16],t[:16])
        if not torch.equal(before,after): raise RuntimeError('Smoke reload changed predictions')
        state['smoke']={'steps':smoke,'microbatch':n,'reload_equal':True,
                        'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                        'peak_reserved_bytes':torch.cuda.max_memory_reserved()}
        del m,opt,loaded,x,t,y,pred,loss,before,after
        torch.cuda.empty_cache()
        session.log({'smoke_passed':1,'fit_windows':state['windows']['fit'],'select_windows':state['windows']['select']})
        state['stage']='training'
        state_path=args.work/'session-state.json'
        state_path.write_text(json.dumps(state,indent=2)+'\n')
        artifact=wandb.Artifact(args.campaign+'-preflight',type='preflight')
        artifact.add_file(str(state_path)); artifact.add_file(str(cache_dir/'manifest.json'))
        session.log_artifact(artifact).wait(timeout=60)
        print('GSF_FORMAL_CAMPAIGN_START '+json.dumps(state),flush=True)
        campaign_dir=args.work/'campaign'
        command([ROOT/'scripts/run_calendar_optimization_campaign.py','--cache',cache_dir,
            '--manifest-sha256',pin,'--out',campaign_dir,'--campaign',args.campaign,
            '--code-commit',actual_commit,'--budget-seconds',max(181,deadline-time.monotonic()-150),'--wandb'],
            deadline-time.monotonic()-130)
        complete=all((campaign_dir/r/'metrics.json').exists() for r in screen.RECIPES)
        state['all_recipes_complete']=complete
        if complete and deadline-time.monotonic()>300:
            state['stage']='development-score'
            command([ROOT/'scripts/score_calendar_optimization_fresh.py','--screen-root',campaign_dir,
                '--cache',cache_dir,'--manifest-sha256',pin,'--prices',prices,
                '--out',args.work/'development-score','--code-commit',actual_commit], deadline-time.monotonic()-130)
            state['status']='complete'; state['development_scored']=True
        else:
            state['status']='partial'; state['development_scored']=False
    except Exception as exc:
        state['status']='failed'
        state['error_type']=type(exc).__name__
        # Error messages are intentionally excluded from public evidence.
        print('GSF_SESSION_FAILED '+json.dumps({'stage':state['stage'],'error_type':type(exc).__name__}),flush=True)
    finally:
        state['elapsed_seconds']=time.monotonic()-STARTED
        state_path=args.work/'session-state.json'
        state_path.write_text(json.dumps(state,indent=2)+'\n')
        public_files.append(state_path)
        for pattern in ('campaign/campaign.json','campaign/*/config.json','campaign/*/metrics.json',
                        'campaign/*/learning-curves.csv','campaign/*/optimizer-steps.csv',
                        'development-score/metrics.json','development-score/frozen-choice.json'):
            public_files.extend(args.work.glob(pattern))
        archive=args.work/'aggregate-evidence.zip'
        with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for file in public_files: z.write(file,file.relative_to(args.work))
        artifact=wandb.Artifact(args.campaign+'-evidence',type='research-evidence',metadata={'status':state['status']})
        artifact.add_file(str(archive))
        uploaded=session.log_artifact(artifact); uploaded.wait(timeout=60)
        session.summary.update(state)
        session.finish(exit_code=0 if state['status']=='complete' else 1)
        print('GSF_SESSION_TERMINAL '+json.dumps(state),flush=True)
    return 0 if state['status']=='complete' else 1


if __name__=='__main__':
    raise SystemExit(main())
