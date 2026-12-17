"""Reproducible paired-donor validation; no claim of clinical response prediction.

Run from any directory: python scripts/revised_study.py
Primary method fixed before evaluation: rank-normalized signed-target influence,
frozen tumor-reference z-scaling, CCC. GSE141945: leave-one-donor-out reference;
GSE303683: reference fitted on GSE141945 tumors, without test-study fitting.
"""

from pathlib import Path
import sys, json, hashlib, platform, re
import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import compute_ras, ranking_stability
from influence import infer_influence, rank_normalize, DEFAULT_NETWORK

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revised"
SEED = 20261114
PRIMARY = "Influence reference CCC"


def load_paired():
    base = ROOT / "data/external"
    a = pd.read_csv(base / "GSE141945/GSE141945_RNAseq.counts.csv.gz", index_col=0)
    am = pd.read_csv(base / "GSE141945/GSE141945_RNAseq.metadata.csv.gz", index_col=0)
    am["Donor"] = am.Patient.str.extract(r"^(\d+)", expand=False)
    am["Model_Type"] = np.where(am.Timepoint.eq("Tumor"), "Tumor", "Organoid")
    am["Study"] = "GSE141945"
    if not set(am.index) == set(a.columns):
        raise ValueError("GSE141945 metadata/expression mismatch.")
    parts = []
    for path in sorted((base / "GSE303683").glob("*.xlsx")):
        x = pd.read_excel(path)
        cols = [c for c in x if re.fullmatch(r"(Tumor|GO)\d+", str(c))]
        x = x.dropna(subset=["gene_symbol"]).groupby("gene_symbol")[cols].sum()
        parts.append(x)
    if len(parts) != 2:
        raise ValueError("Both GSE303683 expression files are required.")
    b = pd.concat(parts, axis=1, join="inner")
    bm = pd.DataFrame(index=b.columns)
    bm["Donor"] = bm.index.str.extract(r"(\d+)$", expand=False)
    bm["Patient"] = bm.Donor
    bm["Timepoint"] = ["Tumor" if c.startswith("Tumor") else "2wk" for c in b]
    bm["Model_Type"] = np.where(bm.Timepoint.eq("Tumor"), "Tumor", "Organoid")
    bm["Study"] = "GSE303683"
    # Only feature availability is shared; no paired labels or expression means.
    genes = a.index.intersection(b.index).sort_values()
    return {"GSE141945": (a.loc[genes, am.index], am), "GSE303683": (b.loc[genes], bm)}


def frozen_scale(x, train):
    sd = train.std(axis=1, ddof=0)
    valid = sd.index[sd > 1e-8]
    return (
        x.loc[valid]
        .sub(train.loc[valid].mean(axis=1), axis=0)
        .div(sd.loc[valid], axis=0)
    )


def donor_average(x, meta, time):
    ids = meta.index[meta.Timepoint.eq(time)]
    return x[ids].T.groupby(meta.loc[ids, "Donor"]).mean().T.sort_index(axis=1)


def summary_from_scores(scores, seed=SEED, permutations=10000):
    # One row per independent donor, one candidate donor per column.
    n = len(scores)
    if n < 2 or scores.shape != (n, n) or list(scores.index) != list(scores.columns):
        raise ValueError("A square, donor-aligned score matrix is required.")
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Donor scores must be finite.")
    a = scores.to_numpy()
    ranks = rankdata(-a, axis=1, method="average")
    diagonal = np.diag(ranks)
    top1 = (diagonal == 1).astype(float)
    rr = 1 / diagonal
    rng = np.random.default_rng(seed)
    boot = rng.integers(n, size=(5000, n))
    null = np.array(
        [
            np.mean(1 / ranks[np.arange(n), rng.permutation(n)])
            for _ in range(permutations)
        ]
    )
    return {
        "N_donors": n,
        "Top1": top1.mean(),
        "Top3": np.mean(diagonal <= 3),
        "MRR": rr.mean(),
        "Median_rank": float(np.median(diagonal)),
        "Top1_CI_low": np.quantile(top1[boot].mean(axis=1), 0.025),
        "Top1_CI_high": np.quantile(top1[boot].mean(axis=1), 0.975),
        "MRR_CI_low": np.quantile(rr[boot].mean(axis=1), 0.025),
        "MRR_CI_high": np.quantile(rr[boot].mean(axis=1), 0.975),
        "MRR_permutation_p": (1 + np.sum(null >= rr.mean() - 1e-12))
        / (permutations + 1),
        "Random_Top1": 1 / n,
        "Random_MRR": np.mean(1 / np.arange(1, n + 1)),
    }, diagonal


def holm(pvals):
    a = np.asarray(pvals)
    order = np.argsort(a)
    adj = np.maximum.accumulate(a[order] * np.arange(len(a), 0, -1))
    out = np.empty_like(a)
    out[order] = np.minimum(adj, 1)
    return out


def audit_legacy():
    records = []
    for name, kind in [("organoid", "Organoid"), ("pdx", "PDX")]:
        m = pd.read_csv(ROOT / f"{name}_metadata_raw.csv", index_col=0)
        for sid, row in m.iterrows():
            records.append(
                {
                    "Sample": sid,
                    "Claimed_model_type": kind,
                    "Title": row["title"],
                    "Source": row["source_name_ch1"],
                    "Reason": (
                        "Non-brain blood/gastrointestinal specimens"
                        if kind == "Organoid"
                        else "Mixed human glioma/normal cohort; xenograft provenance not established"
                    ),
                    "Disposition": "Excluded",
                }
            )
    pd.DataFrame(records).to_csv(OUT / "excluded_legacy_samples.csv", index=False)
    r = pd.read_csv(ROOT / "reference_models_baselines.csv", index_col=0)
    zeros = r.columns[r.abs().sum(axis=0).eq(0)].tolist()
    (OUT / "legacy_audit.json").write_text(
        json.dumps(
            {
                "excluded_mislabeled_samples": len(records),
                "all_zero_legacy_profiles": zeros,
                "legacy_files_preserved": True,
            },
            indent=2,
        )
    )


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    audit_legacy()
    cohorts = load_paired()
    pd.DataFrame({"gene": cohorts["GSE141945"][0].index}).to_csv(
        OUT / "expression_gene_universe.csv", index=False
    )
    # Restrict to the 539 regulators of the published atlas, not every network node.
    atlas = pd.read_csv(ROOT / "patient_influence_full.csv", index_col=0)
    network = pd.read_csv(DEFAULT_NETWORK)
    network = network[network.regulator.isin(atlas.index)]
    network_path = OUT / "fixed_network.csv"
    network.to_csv(network_path, index=False)
    features = {}
    coverages = []
    for study, (expression, meta) in cohorts.items():
        log = np.log2(expression.div(expression.sum(axis=0), axis=1) * 1e6 + 1)
        ranked = rank_normalize(expression)
        inf, cov = infer_influence(expression, network_path)
        cov["Study"] = study
        coverages.append(cov.reset_index())
        features[study] = {
            "Expression log": log,
            "Expression rank": ranked,
            "Influence": inf,
        }
        inf.to_csv(OUT / f"{study}_influence.csv")
        meta.to_csv(OUT / f"{study}_metadata.csv")
        print(
            study,
            expression.shape,
            "eligible regulators",
            len(inf),
            "donors",
            meta.Donor.nunique(),
            flush=True,
        )
    pd.concat(coverages).to_csv(OUT / "regulon_coverage.csv", index=False)
    train_meta = cohorts["GSE141945"][1]
    reference = {
        key: donor_average(val, train_meta, "Tumor")
        for key, val in features["GSE141945"].items()
    }
    for key, val in reference.items():
        pd.DataFrame({"mean": val.mean(axis=1), "std": val.std(axis=1, ddof=0)}).to_csv(
            OUT / f'reference_{key.replace(" ","_")}.csv'
        )
    methods = {
        PRIMARY: ("Influence", "ccc", True),
        "Influence reference Pearson": ("Influence", "pearson", True),
        "Influence sample Pearson": ("Influence", "pearson", False),
        "Influence sample CCC": ("Influence", "ccc", False),
        "Expression log Pearson": ("Expression log", "pearson", False),
        "Expression Spearman": ("Expression rank", "pearson", False),
        "Expression reference CCC": ("Expression rank", "ccc", True),
        "Expression reference Pearson": ("Expression rank", "pearson", True),
    }
    results = []
    details = []
    comparisons = []
    stored = {}
    for study, (_, meta) in cohorts.items():
        times = (
            ["1wk", "2wk", "4wk", "8wk", "12wk"] if study == "GSE141945" else ["2wk"]
        )
        for time in times:
            ids = meta.index[meta.Timepoint.eq(time)]
            if not len(ids):
                continue
            for method, (feature, metric, scale) in methods.items():
                q = donor_average(features[study][feature], meta, "Tumor")
                c = donor_average(features[study][feature], meta, time)
                donors = q.columns.intersection(c.columns)
                if len(donors) < 3:
                    continue
                q = q[donors]
                c = c[donors]
                mat = pd.DataFrame(index=donors, columns=donors, dtype=float)
                for donor in donors:
                    combined = pd.concat(
                        [q[[donor]].rename(columns={donor: "query"}), c], axis=1
                    )
                    if scale:
                        tr = reference[feature]
                        if study == "GSE141945":
                            tr = tr.drop(columns=donor)
                        combined = frozen_scale(combined, tr)
                    s = compute_ras(
                        combined["query"], combined.drop(columns="query"), method=metric
                    )
                    mat.loc[donor] = s.reindex(donors)
                summary, ranks = summary_from_scores(mat)
                results.append(
                    {"Study": study, "Timepoint": time, "Method": method, **summary}
                )
                for donor, rank in zip(donors, ranks):
                    details.append(
                        {
                            "Study": study,
                            "Timepoint": time,
                            "Method": method,
                            "Donor": donor,
                            "Matched_donor_rank": rank,
                            "Reciprocal_rank": 1 / rank,
                            "Predicted_donor": mat.loc[donor].idxmax(),
                        }
                    )
                safe = re.sub(r"[^\w]+", "_", method)
                mat.to_csv(OUT / f"scores_{study}_{time}_{safe}.csv")
                stored[(study, time, method)] = ranks
            for baseline in methods:
                if baseline == PRIMARY or (study, time, PRIMARY) not in stored:
                    continue
                a = 1 / stored[(study, time, PRIMARY)]
                b = 1 / stored[(study, time, baseline)]
                delta = a - b
                rng = np.random.default_rng(SEED)
                ix = rng.integers(len(a), size=(10000, len(a)))
                signs = rng.choice([-1, 1], size=(10000, len(a)))
                comparisons.append(
                    {
                        "Study": study,
                        "Timepoint": time,
                        "Baseline": baseline,
                        "Delta_MRR": delta.mean(),
                        "CI_low": np.quantile(delta[ix].mean(axis=1), 0.025),
                        "CI_high": np.quantile(delta[ix].mean(axis=1), 0.975),
                        "Paired_permutation_p": (
                            1
                            + np.sum(
                                np.abs((delta * signs).mean(axis=1))
                                >= abs(delta.mean()) - 1e-12
                            )
                        )
                        / 10001,
                    }
                )
    res = pd.DataFrame(results)
    res.to_csv(OUT / "paired_retrieval_summary.csv", index=False)
    pd.DataFrame(details).to_csv(OUT / "paired_retrieval_per_donor.csv", index=False)
    comp = pd.DataFrame(comparisons)
    comp["Holm_p"] = np.nan
    # Primary comparison family: seven baselines on the two 2-week cohorts.
    primary = comp.Timepoint.eq("2wk")
    comp.loc[primary, "Holm_p"] = holm(comp.loc[primary, "Paired_permutation_p"])
    comp.to_csv(OUT / "paired_method_comparisons.csv", index=False)
    # Export a coherent library for the app: 64 verified organoid samples; no legacy mixing.
    inf = features["GSE141945"]["Influence"]
    org_ids = train_meta.index[train_meta.Model_Type.eq("Organoid")]
    scaled = frozen_scale(inf, reference["Influence"])
    scaled[org_ids].to_csv(OUT / "verified_organoid_library.csv")
    qids = train_meta.index[train_meta.Model_Type.eq("Tumor")]
    scaled[qids].to_csv(OUT / "verified_tumor_queries.csv")
    exp = frozen_scale(
        features["GSE141945"]["Expression rank"], reference["Expression rank"]
    )
    exp[org_ids].to_csv(OUT / "verified_organoid_expression.csv.gz", compression="gzip")
    exp[qids].to_csv(OUT / "verified_tumor_expression.csv.gz", compression="gzip")
    libmeta = train_meta.loc[org_ids].copy()
    libmeta["Source"] = "GSE141945"
    libmeta["Provenance"] = "Verified paired GBM organoid study"
    libmeta.to_csv(OUT / "verified_organoid_metadata.csv")
    # Feature sensitivity for external queries; template reference is frozen on study 1.
    s2meta = cohorts["GSE303683"][1]
    x = frozen_scale(features["GSE303683"]["Influence"], reference["Influence"])
    q = donor_average(x, s2meta, "Tumor")
    c = donor_average(x, s2meta, "2wk")
    stab = []
    for donor in q:
        frame = ranking_stability(q[donor], c, n_resamples=200, seed=SEED).reset_index(
            names="Candidate_donor"
        )
        frame["Query_donor"] = donor
        stab.append(frame)
    pd.concat(stab).to_csv(OUT / "external_ranking_stability.csv", index=False)
    manifest = {}
    for p in sorted((ROOT / "data").rglob("*")):
        if p.is_file():
            manifest[str(p.relative_to(ROOT))] = hashlib.sha256(
                p.read_bytes()
            ).hexdigest()
    for name in [
        "core.py",
        "influence.py",
        "scripts/revised_study.py",
        "patient_influence_full.csv",
        "patient_influence_full_norm.csv",
        "ccle_baselines.csv",
        "ccle_crispr.csv",
        "reference_metadata.csv",
        "patient_metadata.csv",
        "organoid_metadata_raw.csv",
        "pdx_metadata_raw.csv",
    ]:
        manifest[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    (OUT / "manifest.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "primary_method": PRIMARY,
                "common_gene_count": len(cohorts["GSE141945"][0]),
                "sha256": manifest,
            },
            indent=2,
        )
    )
    print(
        res[res.Timepoint.eq("2wk")][
            ["Study", "Method", "N_donors", "Top1", "MRR", "MRR_permutation_p"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    run()
