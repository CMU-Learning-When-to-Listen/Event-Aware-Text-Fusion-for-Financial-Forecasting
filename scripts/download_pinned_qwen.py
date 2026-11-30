"""Download official Qwen files at a fixed revision and verify every byte hash."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import urllib.request


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();m=json.loads(a.manifest.read_text())
    if m['model_id']!='Qwen/Qwen3-Embedding-0.6B' or not re.fullmatch('[0-9a-f]{40}',m['revision']):
        raise ValueError('Unexpected model or revision')
    a.out.mkdir(parents=True,exist_ok=False)
    for name,expected in m['model_files_sha256'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts or not re.fullmatch('[0-9a-f]{64}',expected):
            raise ValueError('Invalid pinned model file')
        path=a.out/name;path.parent.mkdir(parents=True,exist_ok=True)
        digest=hashlib.sha256();count=0
        url='https://huggingface.co/'+m['model_id']+'/resolve/'+m['revision']+'/'+name
        with urllib.request.urlopen(url,timeout=60) as source,path.open('xb') as dest:
            while block:=source.read(1024*1024):
                count+=len(block)
                if count>1500000000: raise ValueError('Unexpected file size')
                digest.update(block);dest.write(block)
        if digest.hexdigest()!=expected: raise ValueError('Downloaded model hash mismatch: '+name)
        print('Verified',name,count,flush=True)


if __name__=='__main__':main()
