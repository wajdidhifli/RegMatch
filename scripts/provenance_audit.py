"""Fail-closed audit of the supplied reference labels. Never infer model origin from similarity."""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def audited_legacy_library():
    raw = pd.read_csv(ROOT / "ccle_baselines.csv", index_col=0)
    atlas = pd.read_csv(ROOT / "patient_influence_full.csv", index_col=0)
    if not raw.index.is_unique or not raw.columns.is_unique:
        raise ValueError("Duplicate legacy identifiers")
    if raw.isna().any().any():
        raise ValueError("Missing legacy influence values")
    common = atlas.index.intersection(raw.index)
    mu = atlas.loc[common].mean(axis=1)
    sd = atlas.loc[common].std(axis=1, ddof=0)
    good = sd.index[sd > 1e-8]
    normalized = raw.loc[good].sub(mu.loc[good], axis=0).div(sd.loc[good], axis=0)
    metadata = (
        pd.read_csv(ROOT / "reference_metadata.csv", index_col=0)
        .loc[raw.columns]
        .copy()
    )
    metadata["Subtype_Label_Provenance"] = (
        "Inferred from atlas influence centroids; not independent validation"
    )
    metadata["Provenance"] = "Legacy GBM-cRegMap CCLE object; screened cell-line panel"
    return normalized, metadata


if __name__ == "__main__":
    x, m = audited_legacy_library()
    out = ROOT / "results/revised"
    out.mkdir(parents=True, exist_ok=True)
    x.to_csv(out / "legacy_cell_line_library.csv")
    m.to_csv(out / "legacy_cell_line_metadata.csv")
    print(
        f"Audited legacy panel: {x.shape[1]} cell lines. Unverified organoid/PDX panels excluded."
    )
