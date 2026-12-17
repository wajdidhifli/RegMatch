"""Exploratory legacy-panel dependency association with model-label permutations.

CRISPR profiles are permuted as intact columns, preserving repeated line use and
within-line gene dependence. Within-subtype permutations test specificity beyond
atlas-inferred subtype labels. These are not patient functional measurements.
"""

from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
from scipy.special import comb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import compute_ras
from scripts.provenance_audit import audited_legacy_library

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revised"
SEED = 20261114


def run(n_permutations=10000):
    OUT.mkdir(parents=True, exist_ok=True)
    patient = pd.read_csv(ROOT / "patient_influence_full_norm.csv", index_col=0)
    meta = pd.read_csv(ROOT / "patient_metadata.csv", index_col=0)
    library, lmeta = audited_legacy_library()
    cr = pd.read_csv(ROOT / "ccle_crispr.csv", index_col=0).pivot(
        index="gene_name", columns="cell_line", values="dependency"
    )
    lines = library.columns.intersection(cr.columns)
    cr = cr[lines]
    full_genes = cr.index[cr.notna().all(axis=1)]
    cr = cr.loc[full_genes]
    # Remove gene-level general essentiality and line-level screen susceptibility.
    residual = (
        cr.sub(cr.mean(axis=1), axis=0).sub(cr.mean(axis=0), axis=1)
        + cr.to_numpy().mean()
    )
    raw = []
    res = []
    hits = []
    selected = []
    pearson = []
    tf_records = []
    subrecords = []
    for pid in patient:
        q = patient[pid]
        genes = q.nlargest(15).index.intersection(full_genes)
        if len(genes) < 5:
            continue
        s = compute_ras(q, library[lines])
        b = s.idxmax()
        selected.append(lines.get_loc(b))
        pearson.append(
            lines.get_loc(compute_ras(q, library[lines], method="pearson").idxmax())
        )
        raw.append(cr.loc[genes].mean(axis=0).to_numpy())
        res.append(residual.loc[genes].mean(axis=0).to_numpy())
        hits.append((cr.loc[genes] < -0.5).sum(axis=0).to_numpy())
        tf_records.append(
            {
                "Patient": pid,
                "Selected_line": b,
                "N_screened_regulators": len(genes),
                "Patient_regulators": ";".join(genes),
            }
        )
    raw = np.array(raw)
    res = np.array(res)
    hits = np.array(hits)
    selected = np.array(selected)
    pearson = np.array(pearson)
    rows = np.arange(len(raw))
    rand = raw.mean(axis=1)
    rand_res = res.mean(axis=1)
    labels = lmeta.loc[lines, "cRegMap.k7"].to_numpy()
    groups = [np.flatnonzero(labels == s) for s in np.unique(labels)]
    rng = np.random.default_rng(SEED)
    obs = res[rows, selected].mean()
    null = np.empty(n_permutations)
    null_sub = np.empty(n_permutations)
    for i in range(n_permutations):
        perm = rng.permutation(len(lines))
        null[i] = res[rows, perm[selected]].mean()
        perm = np.arange(len(lines))
        for group in groups:
            perm[group] = rng.permutation(group)
        null_sub[i] = res[rows, perm[selected]].mean()
    p_global = (1 + (null <= obs + 1e-15).sum()) / (n_permutations + 1)
    p_sub = (1 + (null_sub <= obs + 1e-15).sum()) / (n_permutations + 1)
    subtype_mean = np.array(
        [raw[i, labels == labels[j]].mean() for i, j in enumerate(selected)]
    )
    static = int(np.argmin(cr.mean(axis=0).to_numpy()))
    summary = {
        "N_patient_queries": len(raw),
        "N_screened_lines": len(lines),
        "essentiality_threshold": -0.5,
        "top_regulators": 15,
        "raw_CCC": raw[rows, selected].mean(),
        "raw_Pearson": raw[rows, pearson].mean(),
        "raw_uniform_expectation": rand.mean(),
        "raw_same_predicted_subtype_expectation": subtype_mean.mean(),
        "raw_global_essentiality_baseline": raw[:, static].mean(),
        "global_baseline_line": lines[static],
        "mean_hits_CCC": hits[rows, selected].mean(),
        "mean_hits_uniform": hits.mean(),
        "mean_double_centered_CCC": obs,
        "mean_double_centered_uniform": rand_res.mean(),
        "intact_line_permutation_p": p_global,
        "within_subtype_line_permutation_p": p_sub,
        "permutations": n_permutations,
        "interpretation": "Exploratory association conditional on legacy atlas and screened line panel; no patient dependency ground truth.",
    }
    (OUT / "dependency_summary.json").write_text(json.dumps(summary, indent=2))
    details = pd.DataFrame(tf_records)
    details["Raw_selected"] = raw[rows, selected]
    details["Raw_uniform"] = rand
    details["Residual_selected"] = res[rows, selected]
    details["Residual_uniform"] = rand_res
    details["Hits_selected"] = hits[rows, selected]
    details.to_csv(OUT / "dependency_per_query.csv", index=False)
    pd.DataFrame({"Global_null": null, "Within_subtype_null": null_sub}).to_csv(
        OUT / "dependency_permutation_null.csv", index=False
    )
    # Descriptive subtype consistency against labels inferred from the same atlas.
    records = []
    perquery = []
    for schema in ["cRegMap.k7", "Verhaak"]:
        valid = meta.index.intersection(patient.columns)
        for method in ["ccc", "pearson", "cosine"]:
            for pid in valid:
                label = meta.loc[pid, schema]
                if pd.isna(label):
                    continue
                top = (
                    compute_ras(patient[pid], library, method=method)
                    .dropna()
                    .nlargest(5)
                    .index
                )
                same = lmeta.loc[top, schema].eq(label).to_numpy()
                available = int(lmeta[schema].eq(label).sum())
                n = len(library.columns)
                for k in [1, 3, 5]:
                    records.append(
                        {
                            "Schema": schema,
                            "Method": method,
                            "Patient": pid,
                            "Subtype": label,
                            "K": k,
                            "Match": int(same[:k].any()),
                            "Random_expectation": 1
                            - comb(n - available, k) / comb(n, k),
                        }
                    )
    df = pd.DataFrame(records)
    df.to_csv(OUT / "subtype_consistency_per_query.csv", index=False)
    tab = (
        df.groupby(["Schema", "Method", "K"])
        .agg(
            Micro=("Match", "mean"),
            Random_expectation=("Random_expectation", "mean"),
            N=("Match", "size"),
        )
        .reset_index()
    )
    macro = (
        df.groupby(["Schema", "Method", "K", "Subtype"])
        .Match.mean()
        .groupby(["Schema", "Method", "K"])
        .mean()
        .rename("Macro")
    )
    tab = tab.merge(macro, on=["Schema", "Method", "K"])
    tab.to_csv(OUT / "subtype_consistency_summary.csv", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
