"""Recover only the 16 named original atlas cohorts from the official GlioVis repo.

Pin Git commit before downloading, verify Git blob SHA1 and archive SHA256.
No paired organoid/test cohort is requested. Default is discovery only.
"""
from pathlib import Path
from urllib.request import Request,urlopen
import argparse
import hashlib
import json

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'scientific/sources/gliovis'
STUDIES=['Bao','Donson','Ducray','Gill','Gravendeel','Grzmil','Ivy_GAP','Kwom',
         'Li','Murat','Oh','Reifenberger','Rembrandt','TCGA_GBM','Vital','Walsh']
REPO='msquatrito/shiny_GlioVis'


def read_json(url):
    return json.load(urlopen(Request(url,headers={'User-Agent':'RegMatch-source-audit'}),timeout=40))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--download',nargs='*',choices=STUDIES,default=None)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=OUT/'repository_manifest.json'
    if manifest.exists():
        info=json.loads(manifest.read_text())
    else:
        head=read_json(f'https://api.github.com/repos/{REPO}/commits/master')
        commit=head['sha']
        tree=read_json(f'https://api.github.com/repos/{REPO}/git/trees/{commit}?recursive=1')
        if tree.get('truncated'):raise ValueError('Incomplete remote inventory')
        blobs={x['path']:x for x in tree['tree']}
        records=[]
        for study in STUDIES:
            path=f'data/datasets/{study}.Rds'
            if path not in blobs:raise ValueError(f'Missing official source {path}')
            x=blobs[path]
            records.append({'study':study,'path':path,'bytes':x['size'],'git_blob_sha1':x['sha'],
                'url':f'https://raw.githubusercontent.com/{REPO}/{commit}/{path}'})
        info={'repository':REPO,'commit':commit,'retrieval_date':'2026-11-15','datasets':records,
              'historical_GBM_cRegMap_source_version_match':'not established',
              'external_paired_cohorts_requested':False}
        manifest.write_text(json.dumps(info,indent=2)+'\n')
    print('Pinned commit',info['commit'],flush=True)
    print('Total listed bytes',sum(x['bytes'] for x in info['datasets']),flush=True)
    if args.download is None:return
    chosen=set(args.download or STUDIES)
    records=[]
    for x in info['datasets']:
        if x['study'] not in chosen:continue
        target=OUT/(x['study']+'.Rds')
        def blob_digest(path):
            h=hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
            with path.open('rb') as f:
                for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
            return h.hexdigest()
        if not target.exists():
            tmp=target.with_suffix('.partial')
            with urlopen(x['url'],timeout=60) as response,tmp.open('wb') as f:
                while True:
                    block=response.read(1024*1024)
                    if not block:break
                    f.write(block)
            if tmp.stat().st_size!=x['bytes'] or blob_digest(tmp)!=x['git_blob_sha1']:
                raise ValueError(f'Source integrity check failed: {x["study"]}')
            tmp.replace(target)
        if blob_digest(target)!=x['git_blob_sha1']:raise ValueError('Existing source file differs from pin')
        h=hashlib.sha256()
        with target.open('rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
        records.append({**x,'sha256':h.hexdigest()})
        print('Verified',x['study'],target.stat().st_size,flush=True)
    # Rebuild receipt from all verified local sources; do not lose earlier receipts.
    receipt=OUT/'download_receipt.json'
    prior=json.loads(receipt.read_text()) if receipt.exists() else []
    merged={r['study']:r for r in prior}
    merged.update({r['study']:r for r in records})
    receipt.write_text(json.dumps(list(merged.values()),indent=2)+'\n')


if __name__=='__main__':main()
