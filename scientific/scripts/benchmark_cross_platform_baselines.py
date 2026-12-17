"""Cross-platform tumor-to-cell-line benchmark across 16 GlioVis cohorts (1,608 tumors) and 41 named CCLE lines.

Compares raw global expression, per-cohort Z-scored expression, Top-2000 HVG expression,
Celligner-style contrastive PCA (cPCA) domain alignment, CoRegNet TF-mRNA expression,
and RegMatch 539-TF Master Regulator Influence metrics on identical tumors and cell lines.
"""

from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scientific.reconstruction.identifiers import restore_R_names
from workflow_extensions import (
    audited_pool,
    compute_extended_ras,
    restore_published_model_classes,
)

OUT = ROOT / "scientific/reports/cross_platform_baselines"


def _matrix_pearson(q_mat, c_mat):
    """(G, Nq) vs (G, Nc) -> (Nq, Nc) Pearson correlation."""
    q = q_mat - q_mat.mean(axis=0, keepdims=True)
    c = c_mat - c_mat.mean(axis=0, keepdims=True)
    qn = np.linalg.norm(q, axis=0, keepdims=True)
    cn = np.linalg.norm(c, axis=0, keepdims=True)
    return (q.T @ c) / (qn.T @ cn + 1e-9)


def _matrix_ccc(q_mat, c_mat):
    """(G, Nq) vs (G, Nc) -> (Nq, Nc) Lin's CCC."""
    mq = q_mat.mean(axis=0)
    mc = c_mat.mean(axis=0)
    vq = q_mat.var(axis=0)
    vc = c_mat.var(axis=0)
    dq = q_mat - mq
    dc = c_mat - mc
    cov = (dq.T @ dc) / q_mat.shape[0]
    den = vq[:, None] + vc[None, :] + (mq[:, None] - mc[None, :]) ** 2 + 1e-9
    return (2.0 * cov) / den


def _matrix_spearman(q_mat, c_mat):
    """(G, Nq) vs (G, Nc) -> (Nq, Nc) Spearman rank correlation."""
    qr = np.apply_along_axis(stats.rankdata, 0, q_mat)
    cr = np.apply_along_axis(stats.rankdata, 0, c_mat)
    return _matrix_pearson(qr, cr)


def _celligner_cpca_align(t_z, c_z, n_pcs=4, alpha=1.0):
    """Contrastive PCA (Warren et al., Nat Commun 2021): remove top tumor-specific variance axes.

    Computes contrastive covariance Sigma_T - alpha * Sigma_C in reduced SVD space of
    concatenated profiles for numerical stability and speed, then projects out the top
    n_pcs tumor-enriched components from tumors (and aligns into the shared intrinsic subspace).
    """
    # Center each domain across samples
    t0 = t_z - t_z.mean(axis=1, keepdims=True)
    c0 = c_z - c_z.mean(axis=1, keepdims=True)
    # Work in the joint top-70 SVD basis (Celligner uses top 70 PCs of combined data)
    joint = np.hstack([t0, c0])
    u, s, _ = np.linalg.svd(joint, full_matrices=False)
    k_basis = min(70, u.shape[1])
    basis = u[:, :k_basis]
    t_proj = basis.T @ t0  # (k_basis, Nt)
    c_proj = basis.T @ c0  # (k_basis, Nc)
    cov_t = (t_proj @ t_proj.T) / max(t_proj.shape[1] - 1, 1)
    cov_c = (c_proj @ c_proj.T) / max(c_proj.shape[1] - 1, 1)
    contrast_cov = cov_t - alpha * cov_c
    eigvals, eigvecs = np.linalg.eigh(contrast_cov)
    # Top n_pcs positive contrastive eigenvectors capture tumor-only (microenvironment/batch) variance
    top_idx = np.argsort(eigvals)[::-1][:n_pcs]
    v_cpca = basis @ eigvecs[:, top_idx]  # (G, n_pcs), orthonormal columns
    # Regress out cPCA components from both tumors and cell lines (Celligner removes from tumors;
    # projecting both onto orthogonal complement guarantees shared tumor-intrinsic subspace)
    t_aligned = t0 - v_cpca @ (v_cpca.T @ t0)
    c_aligned = c0 - v_cpca @ (v_cpca.T @ c0)
    return t_aligned, c_aligned


def _evaluate_scores(score_df, pmeta, meta_pub, study_map, crispr, crispr_spec, top15_pos_map):
    top1 = score_df.idxmax(axis=1)
    counts = top1.value_counts()
    probs = counts.values / counts.sum()
    eff_models = float(np.exp(-np.sum(probs * np.log(probs + 1e-12))))
    max_hub = float(100.0 * counts.iloc[0] / len(top1))
    max_hub_model = str(counts.index[0])

    # Published k7 Top-1 / Top-3 / Top-5 concordance
    valid_pids = [pid for pid in score_df.index if pid in pmeta.index and pd.notna(pmeta.loc[pid, "cRegMap.k7"])]
    t1, t3, t5 = [], [], []
    per_study_t1 = {}
    for pid in valid_pids:
        psub = pmeta.loc[pid, "cRegMap.k7"]
        top5 = score_df.loc[pid].nlargest(5).index
        matches = [meta_pub.loc[c, "cRegMap.k7"] == psub for c in top5]
        t1.append(matches[0])
        t3.append(any(matches[:3]))
        t5.append(any(matches[:5]))
        st = study_map.get(pid, "Unknown")
        per_study_t1.setdefault(st, []).append(matches[0])

    study_accs = {st: float(np.mean(vals)) for st, vals in per_study_t1.items()}
    study_mean = float(np.mean(list(study_accs.values())))
    study_sd = float(np.std(list(study_accs.values()), ddof=1))

    # Mean Top-1 lead margin
    svals = np.sort(score_df.to_numpy(dtype=float), axis=1)[:, ::-1]
    mean_margin = float((svals[:, 0] - svals[:, 1]).mean())

    # DepMap CRISPR-Cas9 enrichment: raw AND double-centered patient-specific (hub-deconfounded)
    cr_models = [c for c in score_df.columns if c in crispr.columns]
    s_cr = score_df[cr_models]
    best_cr = s_cr.idxmax(axis=1)
    worst_cr = s_cr.idxmin(axis=1)
    b_vals = [crispr.loc[top15_pos_map[pid], best_cr[pid]].mean() for pid in valid_pids]
    w_vals = [crispr.loc[top15_pos_map[pid], worst_cr[pid]].mean() for pid in valid_pids]
    _, pval = stats.wilcoxon(b_vals, w_vals, alternative="less")
    delta_cr = float(np.mean(b_vals) - np.mean(w_vals))

    # Patient-specific hub-deconfounded CRISPR (gene- and cell-line-centered)
    b_spec = [crispr_spec.loc[top15_pos_map[pid], best_cr[pid]].mean() for pid in valid_pids]
    w_spec = [crispr_spec.loc[top15_pos_map[pid], worst_cr[pid]].mean() for pid in valid_pids]
    _, pval_spec = stats.wilcoxon(b_spec, w_spec, alternative="less")
    delta_spec = float(np.mean(b_spec) - np.mean(w_spec))

    return {
        "N_tumors": len(valid_pids),
        "N_models": score_df.shape[1],
        "EffModels": eff_models,
        "MaxHubPct": max_hub,
        "MaxHubModel": max_hub_model,
        "LeadMargin": mean_margin,
        "PubK7_Top1": 100.0 * float(np.mean(t1)),
        "PubK7_Top3": 100.0 * float(np.mean(t3)),
        "PubK7_Top5": 100.0 * float(np.mean(t5)),
        "CrossStudy_MeanTop1": 100.0 * study_mean,
        "CrossStudy_SDTop1": 100.0 * study_sd,
        "CRISPR_Delta": delta_cr,
        "CRISPR_PVal": float(pval),
        "CRISPR_Spec_Delta": delta_spec,
        "CRISPR_Spec_PVal": float(pval_spec),
    }, study_accs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reg = pd.read_csv(ROOT / "scientific/reports/published_pipeline/R_name_registry.csv", keep_default_na=False)
    links = pd.read_csv(ROOT / "scientific/reports/published_pipeline/gliovis/atlas_sample_links.csv")
    cw = pd.read_csv(ROOT / "scientific/reports/target_support/numeric_crosswalk.csv")
    # Strictly retain the 41 identifier-matched CCLE cell lines (exclude unresolved NA expression column)
    named_cw = cw[cw["linkage_evidence"].str.contains("identifier match", case=False, na=False)].copy()
    ccle_expr_raw = pd.read_csv(ROOT / "scientific/reports/g1/r_assets/ccle_expression.csv", index_col=0)
    ccle_expr = ccle_expr_raw[named_cw["expression_id"].tolist()].copy()
    ccle_expr.columns = named_cw["stored_profile_id"].tolist()

    # Load all 16 GlioVis studies and restore R-syntactic gene names
    study_frames = {}
    common_genes = set(ccle_expr.index)
    study_map = {}
    for study, grp in links.groupby("study"):
        path = ROOT / f"scientific/reports/published_pipeline/gliovis/{study}_expression.csv.gz"
        raw = pd.read_csv(path, index_col=0)
        restored, _ = restore_R_names(raw, reg)
        # Keep only linked atlas samples in exact atlas_id naming
        sub = restored[grp["source_sample_id"].tolist()].copy()
        sub.columns = grp["atlas_id"].tolist()
        # Drop any non-finite gene rows
        finite_mask = np.isfinite(sub.to_numpy(dtype=float)).all(axis=1)
        sub = sub.loc[finite_mask]
        study_frames[study] = sub
        common_genes &= set(sub.index)
        for aid in grp["atlas_id"]:
            study_map[aid] = study

    common_genes = sorted(common_genes)
    print(f"Loaded 16 GlioVis cohorts ({sum(df.shape[1] for df in study_frames.values())} tumors) x {len(ccle_expr.columns)} named CCLE lines.")
    print(f"Shared unambiguous gene universe across all 16 studies + CCLE: {len(common_genes)} genes.")

    # Assemble raw and per-study Z-scored tumor matrices on common_genes
    raw_parts = []
    z_parts = []
    for study, df in study_frames.items():
        s = df.loc[common_genes].astype(float)
        raw_parts.append(s)
        mu = s.mean(axis=1)
        sd = s.std(axis=1, ddof=0).replace(0.0, np.nan)
        z = s.sub(mu, axis=0).div(sd, axis=0).fillna(0.0)
        z_parts.append(z)

    tumors_raw = pd.concat(raw_parts, axis=1)
    tumors_z = pd.concat(z_parts, axis=1)
    ccle_raw = ccle_expr.loc[common_genes].astype(float)
    c_sd = ccle_raw.std(axis=1, ddof=0).replace(0.0, np.nan)
    ccle_z = ccle_raw.sub(ccle_raw.mean(axis=1), axis=0).div(c_sd, axis=0).fillna(0.0)

    # Load published influence space, metadata, and DepMap CRISPR
    p_inf = pd.read_csv(ROOT / "patient_influence_full_norm.csv", index_col=0)[tumors_raw.columns]
    m_inf_all = pd.read_csv(ROOT / "reference_models_baselines.csv", index_col=0)
    rmeta = pd.read_csv(ROOT / "reference_metadata.csv", index_col=0)
    excl = pd.read_csv(ROOT / "data/quality/excluded_reference_samples.csv")
    orig_cls = pd.read_csv(ROOT / "data/quality/original_model_class_export.csv", index_col=0)
    pmeta = pd.read_csv(ROOT / "patient_metadata.csv", index_col=0)
    crispr = pd.read_csv(ROOT / "ccle_crispr.csv", index_col=0).pivot_table(
        index="gene_name", columns="cell_line", values="dependency"
    )

    m_clean, meta_clean, _ = audited_pool(m_inf_all, rmeta, excl)
    meta_pub = restore_published_model_classes(meta_clean, orig_cls)
    # Match exact 41 named lines across both expression and influence
    model_ids = [c for c in ccle_raw.columns if c in m_clean.columns]
    m_inf = m_clean[model_ids]
    ccle_raw = ccle_raw[model_ids]
    ccle_z = ccle_z[model_ids]
    drift_axis = m_inf.mean(axis=1) - p_inf.mean(axis=1)

    common_cr_tfs = p_inf.index.intersection(crispr.index)
    cr_sub = crispr.loc[common_cr_tfs, [c for c in model_ids if c in crispr.columns]]
    # Double-center CRISPR matrix (subtract gene mean & cell-line mean, add grand mean) to eliminate hub bias
    crispr_spec = cr_sub.sub(cr_sub.mean(axis=1), axis=0).sub(cr_sub.mean(axis=0), axis=1) + float(cr_sub.to_numpy().mean())
    p_cr = p_inf.loc[common_cr_tfs]
    top15_pos_map = {pid: p_cr[pid].sort_values(ascending=False).head(15).index for pid in p_inf.columns}

    # Select Top-2000 HVGs (unsupervised variance across raw tumor profiles after study-mean centering)
    t_centered_list = [df.loc[common_genes].sub(df.loc[common_genes].mean(axis=1), axis=0) for df in study_frames.values()]
    t_centered = pd.concat(t_centered_list, axis=1)
    hvg2000 = t_centered.var(axis=1).nlargest(2000).index.tolist()
    tf_genes = sorted(set(p_inf.index) & set(common_genes))
    print(f"Shared CoRegNet TF mRNA genes: {len(tf_genes)}; HVG subset: {len(hvg2000)}")

    # Celligner-style cPCA alignment on Top-2000 HVGs and on all common genes
    t_cpca_all, c_cpca_all = _celligner_cpca_align(tumors_z.to_numpy(), ccle_z.to_numpy(), n_pcs=4, alpha=1.0)
    t_cpca_hvg, c_cpca_hvg = _celligner_cpca_align(
        tumors_z.loc[hvg2000].to_numpy(), ccle_z.loc[hvg2000].to_numpy(), n_pcs=4, alpha=1.0
    )

    score_matrices = {
        "Raw mRNA (Pearson)": pd.DataFrame(_matrix_pearson(tumors_raw.to_numpy(), ccle_raw.to_numpy()), index=tumors_raw.columns, columns=model_ids),
        "Raw mRNA (Spearman)": pd.DataFrame(_matrix_spearman(tumors_raw.to_numpy(), ccle_raw.to_numpy()), index=tumors_raw.columns, columns=model_ids),
        "Raw mRNA (CCC)": pd.DataFrame(_matrix_ccc(tumors_raw.to_numpy(), ccle_raw.to_numpy()), index=tumors_raw.columns, columns=model_ids),
        "Cohort-Z mRNA (Pearson)": pd.DataFrame(_matrix_pearson(tumors_z.to_numpy(), ccle_z.to_numpy()), index=tumors_z.columns, columns=model_ids),
        "Cohort-Z mRNA (Spearman)": pd.DataFrame(_matrix_spearman(tumors_z.to_numpy(), ccle_z.to_numpy()), index=tumors_z.columns, columns=model_ids),
        "Top-2000 HVG Z-mRNA (Pearson)": pd.DataFrame(_matrix_pearson(tumors_z.loc[hvg2000].to_numpy(), ccle_z.loc[hvg2000].to_numpy()), index=tumors_z.columns, columns=model_ids),
        "Celligner-cPCA All-Genes (Pearson)": pd.DataFrame(_matrix_pearson(t_cpca_all, c_cpca_all), index=tumors_z.columns, columns=model_ids),
        "Celligner-cPCA HVG-2000 (Pearson)": pd.DataFrame(_matrix_pearson(t_cpca_hvg, c_cpca_hvg), index=tumors_z.columns, columns=model_ids),
        "TF-mRNA Raw (Pearson)": pd.DataFrame(_matrix_pearson(tumors_raw.loc[tf_genes].to_numpy(), ccle_raw.loc[tf_genes].to_numpy()), index=tumors_raw.columns, columns=model_ids),
        "TF-mRNA Cohort-Z (Pearson)": pd.DataFrame(_matrix_pearson(tumors_z.loc[tf_genes].to_numpy(), ccle_z.loc[tf_genes].to_numpy()), index=tumors_z.columns, columns=model_ids),
        "TF-mRNA Cohort-Z (Spearman)": pd.DataFrame(_matrix_spearman(tumors_z.loc[tf_genes].to_numpy(), ccle_z.loc[tf_genes].to_numpy()), index=tumors_z.columns, columns=model_ids),
    }

    for meth, label in [
        ("ccc", "RegMatch Influence (CCC)"),
        ("pearson", "RegMatch Influence (Pearson)"),
        ("cosine", "RegMatch Influence (Cosine)"),
        ("euclidean", "RegMatch Influence (Euclidean)"),
        ("salience_weighted", "RegMatch Influence (Salience-Wtd)"),
        ("spearman", "RegMatch Influence (Spearman)"),
        ("culture_debiased", "RegMatch Influence (Debiased)"),
    ]:
        s_inf = pd.DataFrame(
            {pid: compute_extended_ras(p_inf[pid], m_inf, method=meth, drift_axis=drift_axis).values for pid in p_inf.columns},
            index=model_ids,
        ).T
        score_matrices[label] = s_inf

    summary_rows = []
    study_breakdown = {}
    for name, smat in score_matrices.items():
        row, st_acc = _evaluate_scores(smat, pmeta, meta_pub, study_map, crispr, crispr_spec, top15_pos_map)
        row["Method"] = name
        summary_rows.append(row)
        study_breakdown[name] = st_acc

    summary_df = pd.DataFrame(summary_rows)
    cols = ["Method", "N_tumors", "N_models", "EffModels", "MaxHubPct", "MaxHubModel", "LeadMargin",
            "PubK7_Top1", "PubK7_Top3", "PubK7_Top5", "CrossStudy_MeanTop1", "CrossStudy_SDTop1",
            "CRISPR_Delta", "CRISPR_PVal", "CRISPR_Spec_Delta", "CRISPR_Spec_PVal"]
    summary_df = summary_df[cols]
    summary_df.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(study_breakdown).to_csv(OUT / "per_study_top1.csv")
    (OUT / "metadata.json").write_text(json.dumps({
        "n_studies": len(study_frames),
        "n_tumors": int(tumors_raw.shape[1]),
        "n_models_named": len(model_ids),
        "shared_genes": len(common_genes),
        "shared_tf_mrna_genes": len(tf_genes),
        "hvg_count": len(hvg2000),
        "cpca_n_pcs": 4,
        "cpca_alpha": 1.0,
    }, indent=2) + "\n")

    print("\n=== CROSS-PLATFORM BENCHMARK SUMMARY (1,608 Multi-Cohort Tumors x 41 Named CCLE Lines) ===")
    print(summary_df[["Method", "EffModels", "MaxHubPct", "PubK7_Top1", "PubK7_Top5", "CRISPR_Delta", "CRISPR_Spec_Delta", "CRISPR_Spec_PVal"]].to_string(index=False))


if __name__ == "__main__":
    main()
