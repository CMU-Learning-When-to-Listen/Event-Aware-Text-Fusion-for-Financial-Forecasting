"""Inspect archive metadata and hash opaque SP500 bytes; never parse price rows."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import zipfile

EXPECTED='6a873b1d72d27f9188c6bf12acb756775916be8ed9ff42d9e9dd98028f68de2a'
NAMES={'readme.md','readme.txt','metadata.json','manifest.json','dataset_info.json',
       'license.txt','description.txt','source.txt','sources.txt'}


def inspect_archive(archive,source_bytes):
    with zipfile.ZipFile(archive) as z:
        entries=z.infolist()
        h=hashlib.sha256()
        with z.open('Dataset/series/SP500.csv') as stream:
            while block:=stream.read(1024*1024):h.update(block)
        return {'source_file_id':'1fH436rkOHVYIG2JPROrFTXXemnY7JPdB',
            'source_bytes':source_bytes,'member_count':len(entries),
            'metadata_candidates':[x.filename for x in entries
                if x.filename.rsplit('/',1)[-1].lower() in NAMES],
            'series_members':[{'name':x.filename,'bytes':x.file_size,'compressed':x.compress_size,
                'crc32':x.CRC,'zip_date':list(x.date_time)} for x in entries
                if 'series' in x.filename.lower() or x.filename.lower().endswith('.csv')],
            'sp500_sha256':h.hexdigest(),'matches_frozen_project_source':h.hexdigest()==EXPECTED,
            'extensions':dict(collections.Counter(x.filename.rsplit('.',1)[-1].lower()
                if '.' in x.filename.rsplit('/',1)[-1] else '<none>' for x in entries if not x.is_dir())),
            'price_values_parsed':False}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    result=inspect_archive(a.archive,a.archive.stat().st_size)
    with a.out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
