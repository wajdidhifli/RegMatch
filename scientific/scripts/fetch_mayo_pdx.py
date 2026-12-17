"""Fetch official Mayo Clinic GBM PDX study (Vaubel et al., Clin Cancer Res 2020) from cBioPortal DataHub."""
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/external/mayo_pdx"
URL = "https://datahub.assets.cbioportal.org/gbm_mayo_pdx_sarkaria_2019.tar.gz"
KEEP = {
    "data_clinical_patient.txt",
    "data_clinical_sample.txt",
    "data_mrna_seq_rpkm.txt",
    "data_mutations.txt",
    "data_cna.txt",
    "meta_study.txt",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    archive = OUT / "gbm_mayo_pdx_sarkaria_2019.tar.gz"
    if not archive.exists():
        print(f"Downloading {URL} ...")
        req = urllib.request.Request(URL, headers={"User-Agent": "RegMatch/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(archive, "wb") as out_f:
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
    extracted = {}
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf.getmembers():
            base = Path(member.name).name
            if member.isfile() and base in KEEP:
                dest = OUT / base
                with tf.extractfile(member) as src, open(dest, "wb") as dst:
                    dst.write(src.read())
                extracted[base] = {"bytes": dest.stat().st_size, "sha256": sha256(dest)}
    # Remove large methylation-heavy tarball after recording checksum & extracting needed files
    archive_sha = sha256(archive)
    archive.unlink()
    manifest = {
        "study": "gbm_mayo_pdx_sarkaria_2019",
        "citation": "Vaubel et al., Clin Cancer Res 2020; 26(5):1094-1104",
        "source_url": URL,
        "archive_sha256": archive_sha,
        "extracted_files": extracted,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Extracted Mayo Clinic PDX files:", sorted(extracted.keys()))


if __name__ == "__main__":
    main()
