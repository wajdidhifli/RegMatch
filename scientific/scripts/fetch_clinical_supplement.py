"""Fetch public donor metadata only; never expression or retrieval outcomes."""
from pathlib import Path
import json
import urllib.request
from scientific.metrics import sha256

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'scientific/sources/clinical'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    name='NIHMS1545303-supplement-9.xlsx'
    urls=['https://pmc.ncbi.nlm.nih.gov/articles/instance/7556703/bin/'+name,
          'https://pmc.ncbi.nlm.nih.gov/articles/PMC7556703/bin/'+name,
          'https://europepmc.org/articles/PMC7556703/bin/'+name]
    attempts=[]
    for url in urls:
        try:
            request=urllib.request.Request(url,headers={'User-Agent':'RegMatch scientific metadata audit'})
            data=urllib.request.urlopen(request,timeout=30).read()
            if not data.startswith(b'PK'):
                raise ValueError('Response is not an XLSX archive')
            attempts.append({'url':url,'status':'downloaded'})
            break
        except Exception as exc:
            attempts.append({'url':url,'status':'failed','reason':str(exc)})
    else:
        (OUT/'download_attempts.json').write_text(json.dumps(attempts,indent=2)+'\n')
        raise RuntimeError('Public clinical workbook unavailable from checked article links; IDH remains unverified')
    (OUT/'download_attempts.json').write_text(json.dumps(attempts,indent=2)+'\n')
    target=OUT/name
    target.write_bytes(data)
    (OUT/'source.json').write_text(json.dumps({'source_url':url,'retrieved_date':'2026-11-15',
        'purpose':'Public GSE141945 clinical/IDH metadata; table identity must be checked before extraction',
        'sha256':sha256(target)},indent=2)+'\n')
    print(target)


if __name__=='__main__':
    main()
