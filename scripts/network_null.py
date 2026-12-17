"""Exploratory gene-label permutation control, preserving signed network topology.

No parameter selection is made using these results. Missing-target coverage and
regulator overlap are preserved by permuting only measured gene labels.
"""

from pathlib import Path
import sys, json
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from influence import infer_influence
from core import compute_ras
from scripts.revised_study import (
    load_paired,
    donor_average,
    frozen_scale,
    summary_from_scores,
    SEED,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revised"


def evaluate(train, test, tm, sm):
    reference = donor_average(train, tm, "Tumor")
    query = donor_average(test, sm, "Tumor")
    cand = donor_average(test, sm, "2wk")
    donors = query.columns.intersection(cand.columns)
    combined = pd.concat(
        [query[donors].add_prefix("q_"), cand[donors].add_prefix("c_")], axis=1
    )
    z = frozen_scale(combined, reference)
    mat = pd.DataFrame(index=donors, columns=donors, dtype=float)
    for d in donors:
        s = compute_ras(z["q_" + d], z[["c_" + c for c in donors]])
        mat.loc[d] = s.to_numpy()
    # No permutations needed within each null replicate: the endpoint is MRR.
    from scipy.stats import rankdata

    return np.mean(1 / np.diag(rankdata(-mat.to_numpy(), axis=1)))


def run(repetitions=100):
    cohorts = load_paired()
    a, am = cohorts["GSE141945"]
    b, bm = cohorts["GSE303683"]
    edges = pd.read_csv(OUT / "fixed_network.csv")
    rng = np.random.default_rng(SEED)
    genes = a.index
    combined = pd.concat([a.add_prefix("a_"), b.add_prefix("b_")], axis=1)
    records = []
    original = edges.target.copy()
    measured = original.isin(genes)
    temp = OUT / "network_null_edges.csv"
    for rep in range(repetitions):
        mapping = dict(zip(genes, rng.permutation(genes)))
        null = edges.copy()
        null.loc[measured, "target"] = original[measured].map(mapping)
        null.to_csv(temp, index=False)
        inf, _ = infer_influence(combined, temp)
        train = inf.filter(regex="^a_").rename(columns=lambda c: c[2:])
        test = inf.filter(regex="^b_").rename(columns=lambda c: c[2:])
        value = evaluate(train, test, am, bm)
        records.append({"Permutation": rep, "External_MRR": value})
        if rep % 10 == 0:
            print("Network null", rep, "MRR", value, flush=True)
    frame = pd.DataFrame(records)
    temp.unlink(missing_ok=True)
    frame.to_csv(OUT / "network_label_null.csv", index=False)
    summary = pd.read_csv(OUT / "paired_retrieval_summary.csv")
    observed = float(
        summary.loc[
            (summary.Study == "GSE303683")
            & (summary.Timepoint == "2wk")
            & (summary.Method == "Influence reference CCC"),
            "MRR",
        ].iloc[0]
    )
    stats = {
        "repetitions": repetitions,
        "observed_external_MRR": observed,
        "null_mean_MRR": frame.External_MRR.mean(),
        "empirical_p": (1 + (frame.External_MRR >= observed - 1e-12).sum())
        / (repetitions + 1),
        "interpretation": "Exploratory gene-label null; retains signed topology, overlapping regulons and measured-target counts; not a test of clinical validity.",
    }
    (OUT / "network_null_summary.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    run()
