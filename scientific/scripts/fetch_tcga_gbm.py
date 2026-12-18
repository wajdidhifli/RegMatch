"""Fetch official TCGA-GBM 2013 flagship genomic archive (Brennan et al., Cell 2013) from cBioPortal DataHub."""
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/external/tcga_gbm_cbioportal"
STUDY = "gbm_tcga_pub2013"
URL = f"https://datahub.assets.cbioportal.org/{STUDY}.tar.gz"
KEEP_SUFFIXES = (
    "/data_cna.txt",
    "/data_mutations.txt",
    "/data_clinical_sample.txt",
    "/meta_study.txt",
    "/case_lists/cases_cna.txt",
    "/case_lists/cases_sequenced.txt",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    archive = OUT / f"{STUDY}.tar.gz"
    if not archive.exists():
        print(f"Downloading {URL} ...")
        req = urllib.request.Request(URL, headers={"User-Agent": "RegMatch/1.0"})
        with urllib.request.urlopen(req, timeout=180) as r, open(archive, "wb") as out_f:
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)

    extracted = {}
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf.getmembers():
            if member.name.endswith(KEEP_SUFFIXES):
                tf.extract(member, path=OUT, filter="data")
                p = OUT / member.name
                extracted[member.name] = {"bytes": p.stat().st_size, "sha256": sha256(p)}

    manifest = {"source_url": URL, "study": STUDY, "files": extracted}
    (OUT / f"{STUDY}_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Extracted {len(extracted)} files to {OUT / STUDY}")


if __name__ == "__main__":
    main()
