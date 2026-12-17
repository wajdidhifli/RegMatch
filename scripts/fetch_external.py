"""Download only the explicitly identified public GEO supplementary files.

Checksums are recorded in results/revised/manifest.json after analysis. Existing
files are reused; use a fresh directory to audit a new remote version.
"""

from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "GSE141945": (
        "GSE141nnn",
        ["GSE141945_RNAseq.counts.csv.gz", "GSE141945_RNAseq.metadata.csv.gz"],
    ),
    "GSE303683": (
        "GSE303nnn",
        [
            "GSE303683_TPM_Values_17_36_37_38_39_41_42_43.xls.xlsx",
            "GSE303683_TPM_Values_54_57_58.xls.xlsx",
        ],
    ),
}


def run():
    for study, (prefix, names) in FILES.items():
        dest = ROOT / "data/external" / study
        dest.mkdir(parents=True, exist_ok=True)
        for name in names:
            path = dest / name
            if path.exists():
                continue
            url = (
                f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{study}/suppl/{name}"
            )
            temp = path.with_suffix(path.suffix + ".partial")
            print(f"Downloading {url}", flush=True)
            urlretrieve(url, temp)
            temp.replace(path)


if __name__ == "__main__":
    run()
