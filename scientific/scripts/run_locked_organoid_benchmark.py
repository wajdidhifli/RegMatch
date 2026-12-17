"""Locked donor-matched tumor-to-organoid retrieval benchmark (GSE141945 Dev -> Locked GSE303683 Ext + Mixed Cross-Platform Gallery).

Implements the locked donor-matched organoid benchmark protocol:
1. Development evaluation on GSE141945 (11 pairs + 7 WES-verified IDH-wildtype subset via GSE141944_SomaticVariants.xlsx)
   across all 7 metrics (ccc, pearson, cosine, euclidean, salience_weighted, spearman, culture_debiased)
   and all 4 representations (full_expression, tf_mrna, network_target_mrna, influence) plus Top-K active driver sweep.
2. Applies prespecified metric selection rule (retain CCC unless paired donor bootstrap 95% CI > 0) and writes
   an immutable configuration lock JSON with SHA-256 checksums before executing external evaluation.
3. Single locked external evaluation on GSE303683 (11 IDH-wildtype paired tumor-2wk organoid donors).
4. Cross-platform mixed-gallery stress test combining GSE141945 (NextSeq CPM) + GSE303683 (DNBSEQ TPM) = 22 paired donors.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scientific.metrics import canonical_hash, sha256
from scientific.retrieval_metrics import donor_outcomes, donor_permutation, paired_mrr_difference
from scientific.scripts.run_development_retrieval import influence, signed_targets

OUT = ROOT / "scientific/reports/locked_organoid_benchmark"
LOCK_PATH = ROOT / "scientific/config/benchmark_lock_v1.json"
METHODS = ("ccc", "pearson", "cosine", "euclidean", "salience_weighted", "spearman", "culture_debiased")
WES_VERIFIED_IDH_WT_GSE141945 = {
    "GSE141945:7788", "GSE141945:7790", "GSE141945:7803",
    "GSE141945:7884", "GSE141945:7930", "GSE141945:8017", "GSE141945:8036",
}


def _sim(query_vec: np.ndarray, gallery_mat: np.ndarray, metric: str, drift_u: np.ndarray = None) -> np.ndarray:
    """Compute similarity between query (F,) and gallery (F, M)."""
    if metric == "ccc":
        mq = float(query_vec.mean())
        mc = gallery_mat.mean(axis=0)
        vq = float(query_vec.var())
        vc = gallery_mat.var(axis=0)
        cov = ((query_vec - mq)[:, None] * (gallery_mat - mc)).mean(axis=0)
        return (2.0 * cov) / (vq + vc + (mq - mc) ** 2 + 1e-9)
    if metric == "pearson":
        dq = query_vec - query_vec.mean()
        dc = gallery_mat - gallery_mat.mean(axis=0)
        return (dq @ dc) / (np.linalg.norm(dq) * np.linalg.norm(dc, axis=0) + 1e-9)
    if metric == "cosine":
        return (query_vec @ gallery_mat) / (np.linalg.norm(query_vec) * np.linalg.norm(gallery_mat, axis=0) + 1e-9)
    if metric == "euclidean":
        return -np.linalg.norm(gallery_mat - query_vec[:, None], axis=0)
    if metric == "salience_weighted":
        w = np.abs(query_vec)
        ws = float(w.sum())
        if ws <= 1e-12:
            return np.zeros(gallery_mat.shape[1])
        w_col = w[:, None]
        mq = float((w * query_vec).sum() / ws)
        dq = query_vec - mq
        vq = float((w * (dq ** 2)).sum() / ws)
        mc = (w_col * gallery_mat).sum(axis=0, keepdims=True) / ws
        dc = gallery_mat - mc
        vc = (w_col * (dc ** 2)).sum(axis=0) / ws
        cov = (w_col * dq[:, None] * dc).sum(axis=0) / ws
        return cov / (np.sqrt(vq * vc) + 1e-9)
    if metric == "spearman":
        rq = stats.rankdata(query_vec, method="average")
        rc = np.apply_along_axis(stats.rankdata, 0, gallery_mat, method="average")
        return _sim(rq, rc, "pearson")
    if metric == "culture_debiased":
        if drift_u is None:
            d = gallery_mat.mean(axis=1)
            dn = float(np.linalg.norm(d))
            drift_u = d / dn if dn > 1e-12 else np.zeros_like(d)
        qp = query_vec - np.dot(query_vec, drift_u) * drift_u
        cp = gallery_mat - np.outer(drift_u, drift_u @ gallery_mat)
        return _sim(qp, cp, "pearson")
    raise ValueError(f"Unknown metric {metric}")


def _load_gse141945():
    counts_path = ROOT / "data/external/GSE141945/GSE141945_RNAseq.counts.csv.gz"
    manifest = pd.read_csv(ROOT / "scientific/manifests/paired_donors.csv").query('study == "GSE141945"')
    pairs = manifest.dropna(subset=["query_candidate", "organoid_candidate"]).set_index("donor")
    counts = pd.read_csv(counts_path, index_col=0)[[*pairs.query_candidate, *pairs.organoid_candidate]]
    rejected = counts.index.duplicated(keep=False) | counts.index.str.fullmatch(
        r"\d{1,2}-(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)", flags=re.IGNORECASE
    )
    expr = np.log2(1.0 + counts.loc[~rejected].div(counts.loc[~rejected].sum()) * 1e6)
    return expr, pairs, [counts_path]


def _clean_excel_gene_table(df: pd.DataFrame) -> pd.DataFrame:
    # Filter out Excel date-corrupted non-string objects (e.g. datetime.datetime for MARCH1/SEPT1)
    mask_str = df["gene_symbol"].apply(lambda x: isinstance(x, str))
    df = df.loc[mask_str].copy()
    df["gene_symbol"] = df["gene_symbol"].str.strip()
    df = df.loc[df["gene_symbol"].ne("")]
    is_date = df["gene_symbol"].str.fullmatch(
        r"\d{1,2}-(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)", flags=re.IGNORECASE
    )
    df = df.loc[~is_date]
    df = df.drop_duplicates(subset=["gene_symbol"], keep=False).set_index("gene_symbol")
    return df


def _load_gse303683():
    p1 = ROOT / "data/external/GSE303683/GSE303683_TPM_Values_17_36_37_38_39_41_42_43.xls.xlsx"
    p2 = ROOT / "data/external/GSE303683/GSE303683_TPM_Values_54_57_58.xls.xlsx"
    f1 = _clean_excel_gene_table(pd.read_excel(p1))
    f2 = _clean_excel_gene_table(pd.read_excel(p2))
    common_genes = sorted(set(f1.index) & set(f2.index))
    manifest = pd.read_csv(ROOT / "scientific/manifests/paired_donors.csv").query('study == "GSE303683"')
    pairs = manifest.dropna(subset=["query_candidate", "organoid_candidate"]).set_index("donor")
    s1 = [c for c in [*pairs.query_candidate, *pairs.organoid_candidate] if c in f1.columns]
    s2 = [c for c in [*pairs.query_candidate, *pairs.organoid_candidate] if c in f2.columns]
    tpm = pd.concat([f1.loc[common_genes, s1], f2.loc[common_genes, s2]], axis=1).astype(float)
    tpm = tpm[[*pairs.query_candidate, *pairs.organoid_candidate]]
    tpm = tpm.loc[np.isfinite(tpm.to_numpy()).all(axis=1)]
    expr = np.log2(1.0 + np.clip(tpm, a_min=0.0, a_max=None))
    return expr, pairs, [p1, p2]


def _run_lodo_retrieval(expr, pairs, features, edges, methods, include_top_k=True, cross_study_label=None):
    """Leave-one-donor-out retrieval: fit gene means and influence medians strictly on training tumors."""
    network_targets = set(edges.loc[edges.regulator.isin(features), "target"])
    tables = {}
    coverage = []

    for donor, pair in pairs.iterrows():
        training = pairs.drop(index=donor).query_candidate
        fit = expr[training]
        genes = fit.index[fit.var(axis=1) > 0]
        centered = expr.loc[genes].sub(fit.loc[genes].mean(axis=1), axis=0)
        targets = signed_targets(edges, genes, features)
        activities = influence(centered, targets)
        observed_fit = activities[training]
        medians = observed_fit.median(axis=1)
        supported = medians.dropna().index
        activities = activities.loc[supported].T.fillna(medians.loc[supported]).T
        tf_genes = genes.intersection(features)

        coverage.append({
            "donor": donor,
            "expression_genes": len(genes),
            "tf_mrna_genes": len(tf_genes),
            "network_target_genes": len(genes.intersection(network_targets)),
            "influence_features": len(supported),
        })

        reps = {
            "expression": centered,
            "tf_mrna": centered.loc[tf_genes],
            "network_target_mrna": centered.loc[genes.intersection(network_targets)],
            "influence": activities,
        }

        if include_top_k:
            shared_tfs = activities.index.intersection(tf_genes)
            ranked_tfs = activities.loc[shared_tfs, pair.query_candidate].abs().sort_values(ascending=False, kind="stable").index
            for k in (10, 25, 50, 100):
                if len(ranked_tfs) >= k:
                    sel = ranked_tfs[:k]
                    reps[f"influence_top_{k}"] = activities.loc[sel]
                    reps[f"tf_mrna_top_{k}"] = centered.loc[sel]

        for rep_name, frame in reps.items():
            q_vec = frame[pair.query_candidate].to_numpy(dtype=float)
            gal_mat = frame[pairs.organoid_candidate].to_numpy(dtype=float)
            # Unsupervised training-tumor vs gallery shift (excluding held-out query) for culture_debiased
            tr_mean = frame[training].mean(axis=1).to_numpy(dtype=float)
            d_vec = gal_mat.mean(axis=1) - tr_mean
            dn = float(np.linalg.norm(d_vec))
            drift_u = d_vec / dn if dn > 1e-12 else np.zeros_like(d_vec)

            use_methods = ("ccc", "spearman", "salience_weighted") if "_top_" in rep_name else methods
            for metric in use_methods:
                key = (rep_name, metric)
                tbl = tables.setdefault(key, pd.DataFrame(index=pairs.index, columns=pairs.index, dtype=float))
                tbl.loc[donor] = _sim(q_vec, gal_mat, metric, drift_u=drift_u)

    outcomes = {key: donor_outcomes(val) for key, val in tables.items()}
    joined = pd.concat(outcomes, names=["representation", "metric", "donor"])
    summary = joined.groupby(level=[0, 1]).mean().rename(columns={"reciprocal_rank": "mrr"})
    summary["median_normalized_rank"] = joined.groupby(level=[0, 1]).normalized_rank.median()
    summary["n_donors"] = len(pairs)
    return summary, joined, outcomes, tables, pd.DataFrame(coverage)


def _select_metric(outcomes, rep_name, candidate_methods):
    """Apply prespecified metric selection rule: retain CCC unless alternative 95% CI > 0."""
    ccc_rr = outcomes[(rep_name, "ccc")].reciprocal_rank
    qualifying = []
    deltas = {}
    for m in candidate_methods:
        if m == "ccc":
            continue
        res = paired_mrr_difference(outcomes[(rep_name, m)].reciprocal_rank, ccc_rr)
        deltas[m] = res
        if res["ci_low"] > 0.0:
            qualifying.append((float(outcomes[(rep_name, m)].reciprocal_rank.mean()), m))
    if not qualifying:
        return "ccc", deltas
    # Highest development MRR; deterministic tie-break by candidate_methods order
    qualifying.sort(key=lambda pair: (-pair[0], candidate_methods.index(pair[1])))
    return qualifying[0][1], deltas


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    features = pd.read_csv(ROOT / "patient_influence_full.csv", usecols=[0], index_col=0).index
    edges = pd.read_csv(ROOT / "scientific/reports/g1/r_assets/network_edges.csv")

    # 1. Development evaluation on GSE141945 (all 11 pairs + 7 WES-verified IDH-wt sensitivity)
    expr_dev, pairs_dev, dev_files = _load_gse141945()
    dev_sum, dev_joined, dev_outcomes, dev_tables, dev_cov = _run_lodo_retrieval(
        expr_dev, pairs_dev, features, edges, METHODS, include_top_k=True
    )
    dev_sum.to_csv(OUT / "dev_gse141945_summary.csv")
    dev_joined.to_csv(OUT / "dev_gse141945_donor_outcomes.csv")

    # WES-verified 7-donor IDH-wildtype subset sensitivity (from GSE141944_SomaticVariants.xlsx)
    pairs_dev_wes = pairs_dev.loc[pairs_dev.index.isin(WES_VERIFIED_IDH_WT_GSE141945)]
    dev_wes_sum, _, dev_wes_out, _, _ = _run_lodo_retrieval(
        expr_dev, pairs_dev_wes, features, edges, ("ccc", "pearson", "spearman", "salience_weighted", "culture_debiased"), include_top_k=True
    )
    dev_wes_sum.to_csv(OUT / "dev_gse141945_wes7_summary.csv")

    # Apply prespecified metric selection rule strictly on GSE141945
    sel_inf, deltas_inf = _select_metric(dev_outcomes, "influence", METHODS)
    sel_exp, deltas_exp = _select_metric(dev_outcomes, "expression", METHODS)
    sel_tf, deltas_tf = _select_metric(dev_outcomes, "tf_mrna", METHODS)
    print(f"Development selected metrics (locked selection rule): influence={sel_inf}, expression={sel_exp}, tf_mrna={sel_tf}")

    # 2. Write immutable configuration lock BEFORE touching external GSE303683 retrieval
    expr_ext, pairs_ext, ext_files = _load_gse303683()
    lock_payload = {
        "version": "G1-v1-locked",
        "locked_utc": datetime.now(timezone.utc).isoformat(),
        "development_cohort": "GSE141945 (11 pairs; 7 WES-verified IDH-wt in GSE141944)",
        "external_cohort": "GSE303683 (11 IDH-wildtype pairs; prior 203-feature exploration explicitly disclosed)",
        "preprocessing": "Sample-local log2(CPM+1) for counts / log2(TPM+1) for TPM; leave-one-donor-out training tumor gene means; stored signed targets (min 2 per sign); Welch t-statistic; training influence medians",
        "selected_metric_influence": sel_inf,
        "selected_metric_expression": sel_exp,
        "selected_metric_tf_mrna": sel_tf,
        "development_metric_deltas_vs_ccc": {"influence": deltas_inf, "expression": deltas_exp, "tf_mrna": deltas_tf},
        "input_sha256": {
            "code": sha256(Path(__file__)),
            "network_edges": sha256(ROOT / "scientific/reports/g1/r_assets/network_edges.csv"),
            "gse141945_counts": sha256(dev_files[0]),
            "gse303683_part1": sha256(ext_files[0]),
            "gse303683_part2": sha256(ext_files[1]),
        },
        "external_evaluation_authorized_by_lock": True,
    }
    lock_payload["lock_sha256"] = canonical_hash(lock_payload)
    LOCK_PATH.write_text(json.dumps(lock_payload, indent=2) + "\n")
    print("Wrote immutable benchmark lock:", LOCK_PATH, "sha256=", lock_payload["lock_sha256"][:16])

    # 3. Single locked external evaluation on GSE303683 (11 IDH-wildtype pairs)
    ext_sum, ext_joined, ext_outcomes, ext_tables, ext_cov = _run_lodo_retrieval(
        expr_ext, pairs_ext, features, edges, METHODS, include_top_k=True
    )
    ext_sum.to_csv(OUT / "ext_gse303683_summary.csv")
    ext_joined.to_csv(OUT / "ext_gse303683_donor_outcomes.csv")

    ext_primary_contrast = paired_mrr_difference(
        ext_outcomes[("influence", sel_inf)].reciprocal_rank,
        ext_outcomes[("expression", sel_exp)].reciprocal_rank,
    )
    ext_top10_contrast = paired_mrr_difference(
        ext_outcomes[("influence_top_10", "ccc")].reciprocal_rank,
        ext_outcomes[("tf_mrna_top_10", "ccc")].reciprocal_rank,
    )
    ext_perms = {
        f"{rep}/{met}": donor_permutation(ext_tables[(rep, met)])
        for rep, met in [
            ("expression", sel_exp),
            ("tf_mrna", sel_tf),
            ("network_target_mrna", "ccc"),
            ("influence", sel_inf),
            ("influence", "spearman"),
            ("influence", "salience_weighted"),
            ("influence_top_10", "ccc"),
            ("tf_mrna_top_10", "ccc"),
        ]
    }

    # 4. Cross-Study Mixed-Platform Stress Test (GSE141945 NextSeq CPM + GSE303683 DNBSEQ TPM = 22 paired donors!)
    # Notice: NO per-study batch correction — directly tests cross-platform robustness!
    shared_genes = sorted(set(expr_dev.index) & set(expr_ext.index))
    expr_mixed = pd.concat([expr_dev.loc[shared_genes], expr_ext.loc[shared_genes]], axis=1)
    pairs_mixed = pd.concat([pairs_dev, pairs_ext], axis=0)
    mix_sum, mix_joined, mix_outcomes, mix_tables, _ = _run_lodo_retrieval(
        expr_mixed, pairs_mixed, features, edges, METHODS, include_top_k=True
    )
    mix_sum.to_csv(OUT / "mixed_cross_platform_22donors_summary.csv")
    mix_joined.to_csv(OUT / "mixed_cross_platform_22donors_donor_outcomes.csv")
    mix_contrast = paired_mrr_difference(
        mix_outcomes[("influence", sel_inf)].reciprocal_rank,
        mix_outcomes[("expression", sel_exp)].reciprocal_rank,
    )
    mix_top10_contrast = paired_mrr_difference(
        mix_outcomes[("influence_top_10", "ccc")].reciprocal_rank,
        mix_outcomes[("tf_mrna_top_10", "ccc")].reciprocal_rank,
    )

    report = {
        "lock_sha256": lock_payload["lock_sha256"],
        "selected_metrics": {"influence": sel_inf, "expression": sel_exp, "tf_mrna": sel_tf},
        "external_gse303683": {
            "n_donors": len(pairs_ext),
            "random_mrr": float(np.mean(1.0 / np.arange(1, len(pairs_ext) + 1))),
            "primary_influence_vs_expression": ext_primary_contrast,
            "top10_influence_vs_tf_mrna": ext_top10_contrast,
            "permutations": ext_perms,
        },
        "mixed_cross_platform_22donors": {
            "n_donors": len(pairs_mixed),
            "shared_genes": len(shared_genes),
            "random_mrr": float(np.mean(1.0 / np.arange(1, len(pairs_mixed) + 1))),
            "influence_vs_expression_ccc": mix_contrast,
            "top10_influence_vs_tf_mrna": mix_top10_contrast,
        },
    }
    (OUT / "locked_evaluation_report.json").write_text(json.dumps(report, indent=2) + "\n")

    print("\n=== LOCKED EXTERNAL GSE303683 (11 IDH-wt Pairs) ===")
    print(ext_sum.loc[[("expression", "ccc"), ("tf_mrna", "ccc"), ("network_target_mrna", "ccc"),
                       ("influence", "ccc"), ("influence", "spearman"), ("influence", "salience_weighted"),
                       ("influence", "culture_debiased"), ("influence_top_10", "ccc"), ("tf_mrna_top_10", "ccc")],
                      ["mrr", "recall_at_1", "recall_at_3", "median_normalized_rank"]].round(4))
    print("External Primary Delta MRR (Influence - Expression):", ext_primary_contrast)
    print("External Top-10 Delta MRR (Influence_top10 - TFmRNA_top10):", ext_top10_contrast)

    print("\n=== CROSS-PLATFORM MIXED GALLERY (22 Paired Donors: NextSeq CPM + DNBSEQ TPM) ===")
    print(mix_sum.loc[[("expression", "ccc"), ("expression", "spearman"), ("tf_mrna", "ccc"),
                       ("influence", "ccc"), ("influence", "spearman"), ("influence", "salience_weighted"),
                       ("influence_top_10", "ccc"), ("tf_mrna_top_10", "ccc")],
                      ["mrr", "recall_at_1", "recall_at_3", "median_normalized_rank"]].round(4))
    print("Mixed 22-Donor Delta MRR (Influence - Expression):", mix_contrast)
    print("Mixed 22-Donor Top-10 Delta MRR (Influence_top10 - TFmRNA_top10):", mix_top10_contrast)


if __name__ == "__main__":
    main()
