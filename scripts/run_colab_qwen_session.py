"""Run a fixed train-only two-policy encoding comparison, never forecast labels."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

STARTED=time.monotonic()
ROOT=Path(__file__).resolve().parents[1]


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--input-zip',type=Path,required=True)
    p.add_argument('--code-commit',required=True)
    p.add_argument('--budget-seconds',type=float,required=True)
    a=p.parse_args()
    if not 600<a.budget_seconds<=5400:raise ValueError('Invalid session budget')
    deadline=STARTED+a.budget_seconds
    def run(parts):
        remaining=deadline-time.monotonic()-150
        if remaining<180:raise TimeoutError('Insufficient remaining time')
        child=subprocess.Popen([sys.executable,*map(str,parts)],cwd=ROOT)
        try:
            code=child.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            import psutil
            proc=psutil.Process(child.pid)
            for sub in reversed(proc.children(recursive=True)):
                try:sub.kill()
                except psutil.NoSuchProcess:pass
            proc.kill();child.wait();raise
        if code:raise RuntimeError('Encoding stage failed: '+str(code))
    if digest(a.input_zip)!='9c9fa4f34c91a9727d05df3c9f954f2c3db7c7e0da82f4b337a5b08e77eb72db':
        raise ValueError('Training ZIP mismatch')
    inputs=a.work/'inputs';inputs.mkdir(exist_ok=False)
    with zipfile.ZipFile(a.input_zip) as z:
        if set(z.namelist())!={'train.jsonl','model-shas.json'}:raise ValueError('Unexpected archive contents')
        for name in z.namelist():
            with (inputs/name).open('xb') as out:out.write(z.read(name))
    manifest=ROOT/'experiments/fed-qwen-model-default-v2/train-cache.json'
    expected=json.loads(manifest.read_text())
    if json.loads((inputs/'model-shas.json').read_text())!=expected['model_files_sha256']:
        raise ValueError('Model manifest mismatch')
    model=a.work/'model'
    run([ROOT/'scripts/download_pinned_qwen.py','--manifest',manifest,'--out',model])
    for policy in ['raw-content-v1','model-default-v2']:
        run([ROOT/'scripts/run_colab_qwen_training_cache.py','--model-dir',model,
             '--text-dir',inputs,'--expected-model-manifest',inputs/'model-shas.json',
             '--out',a.work/policy,'--code-commit',a.code_commit,
             '--budget-seconds',min(5400,deadline-time.monotonic()-150),
             '--input-policy',policy])
    import numpy as np
    arrays={k:np.load(a.work/k/'cache/train.npz',allow_pickle=False) for k in ['raw-content-v1','model-default-v2']}
    raw,fixed=arrays.values()
    for field in ['event_ids','doc_offsets','chunk_token_counts','doc_token_counts','first2048_token_counts']:
        if not np.array_equal(raw[field],fixed[field]):raise ValueError('Unmatched encoding inputs')
    comparison={'kind':'train-only framing diagnostic','code_commit':a.code_commit,
                'forecast_outcomes_opened':False,'documents':len(raw['event_ids']),
                'limitation':'Representation changes are not evidence of better semantics or forecasts.'}
    for field in ['chunk_embeddings','first2048_embeddings']:
        dot=np.sum(raw[field]*fixed[field],axis=1)
        if not np.isfinite(dot).all():raise ValueError('Nonfinite cosine')
        comparison[field]={'pairs':len(dot),'cosine_mean':float(dot.mean()),
                           'cosine_quantiles':np.quantile(dot,[0,.05,.5,.95,1]).tolist()}
    (a.work/'framing-comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
    with zipfile.ZipFile(a.work/'private-qwen-cache.zip','x',zipfile.ZIP_DEFLATED) as z:
        z.write(a.work/'framing-comparison.json','framing-comparison.json')
        for policy in arrays:
            for name in ['receipt.json','cache/aggregate.json','cache/train.npz']:
                z.write(a.work/policy/name,policy+'/'+name)
    print('GSF_SESSION_TERMINAL '+json.dumps({'status':'complete','phase':'train-only text framing','documents':comparison['documents']}),flush=True)


if __name__=='__main__':main()
