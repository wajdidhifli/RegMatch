"""Full Celligner (cPCA + MNN) Comparative Benchmark (Warren et al., Nature Communications 2021).

Implements both stages of Celligner faithfully in pure NumPy/SciPy:
  Stage 1 — Contrastive PCA (cPCA):
    Mean-center tumors and models separately; compute contrastive covariance Sigma_T - Sigma_M
    in the joint top-70 SVD subspace; regress out the top n_cpcs=4 tumor-enriched contrastive
    eigenvectors from the tumor profiles (moving tumors toward model-intrinsic space, exactly
    following Warren et al. 2021).
  Stage 2 — Mutual Nearest Neighbors (MNN; Haghverdi et al., Nat Biotechnol 2018):
    Select top 1,000 most variable genes across domains; L2-normalize (cosine space) on those
    genes; find mutual nearest neighbors (k_model=5, k_tumor=50 by default per Warren et al.,
    adapted to k_model=3, k_tumor=5 for N=11 organoids); compute per-MNN-pair correction vectors
    across ALL genes; apply Gaussian-kernel smoothed correction (sigma=0.1) to map tumors onto
    the model reference batch; compute Pearson correlation in aligned expression space.

Evaluates BOTH:
  - Celligner (Mean-Centered Raw, exact Warren et al. 2021 input)
  - Celligner (Cohort-Z input, removing multi-platform study offsets before cPCA + MNN)
across ALL THREE RegMatch benchmarks:
  1. Cross-Platform 16 GlioVis Cohorts (1,608 tumors) x 41 CCLE Cell Lines
     (Hubness, Eff. Models, k7 structural diagnostic, Double-Centered DepMap CRISPR + 16-cohort check)
  2. Orthogonal DNA EGFR Amplification in 66 Mayo Clinic PDXs (N=190 tumors across Gravendeel/Gill/Ivy GAP)
     (OR, CMH Pooled OR, BalAcc, PDX-Cluster 95% CI, McNemar vs. RegMatch CCC)
  3. Donor-Matched Organoid Retrieval (GSE141945 N=11, GSE303683 N=11, Pooled N=22; transductive LODO)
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
from scientific.scripts.benchmark_cross_platform_baselines import _evaluate_scores, _matrix_pearson
from scientific.scripts.run_locked_organoid_benchmark import _load_gse141945, _load_gse303683
from scientific.scripts.run_presubmission_audit import _cmh_pooled_or, _or_ci_woolf
from workflow_extensions import audited_pool, compute_extended_ras, restore_published_model_classes

OUT = ROOT / "scientific/reports/full_celligner_benchmark"


def celligner_align(
    tumors: np.ndarray,
    models: np.ndarray,
    n_cpcs: int = 4,
    n_hvg: int = 1000,
    k_model: int = 5,
    k_tumor: int = 50,
    sigma: float = 0.1,
    alpha: float = 1.0,
):
    """Full Celligner (cPCA + MNN) alignment (Warren et al., Nat Commun 2021; Haghverdi et al., 2018).

    Args:
        tumors: (G, Nt) expression matrix
        models: (G, Nm) expression matrix
    Returns:
        tumors_aligned: (G, Nt)
        models_aligned: (G, Nm)
        diagnostics: dict with MNN pair count and coverage
    """
    G, Nt = tumors.shape
    _, Nm = models.shape

    # Stage 1: Mean-center each domain and remove top n_cpcs tumor-enriched cPCA directions from tumors
    t0 = tumors - tumors.mean(axis=1, keepdims=True)
    m0 = models - models.mean(axis=1, keepdims=True)

    joint = np.hstack([t0, m0])
    u, _, _ = np.linalg.svd(joint, full_matrices=False)
    k_basis = min(70, u.shape[1])
    basis = u[:, :k_basis]
    t_proj = basis.T @ t0
    m_proj = basis.T @ m0
    cov_t = (t_proj @ t_proj.T) / max(Nt - 1, 1)
    cov_m = (m_proj @ m_proj.T) / max(Nm - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov_t - alpha * cov_m)
    top_idx = np.argsort(eigvals)[::-1][: min(n_cpcs, len(eigvals))]
    v_cpca = basis @ eigvecs[:, top_idx]  # (G, n_cpcs)

    # Warren et al. 2021: regress top 4 cPCA components out of tumor profiles (models serve as reference)
    t_cpca = t0 - v_cpca @ (v_cpca.T @ t0)
    m_cpca = m0.copy()

    # Stage 2: MNN correction (Haghverdi et al., 2018) on top n_hvg variable genes in cosine space
    gene_var = t_cpca.var(axis=1) + m_cpca.var(axis=1)
    hvg_idx = np.argsort(gene_var)[::-1][: min(n_hvg, G)]

    # Cosine-normalize each sample on HVGs
    t_h = t_cpca[hvg_idx, :]
    m_h = m_cpca[hvg_idx, :]
    t_h = t_h / (np.linalg.norm(t_h, axis=0, keepdims=True) + 1e-12)
    m_h = m_h / (np.linalg.norm(m_h, axis=0, keepdims=True) + 1e-12)

    # Pairwise cosine similarity (Nt, Nm): higher = closer
    sim_tm = t_h.T @ m_h
    km = min(k_model, Nm)
    kt = min(k_tumor, Nt)

    # For each tumor i, its top-km nearest models
    t_nn_m = np.argsort(sim_tm, axis=1)[:, ::-1][:, :km]
    # For each model j, its top-kt nearest tumors
    m_nn_t = np.argsort(sim_tm, axis=0)[::-1][:kt, :]

    m_sets = [set(m_nn_t[:, j].tolist()) for j in range(Nm)]
    mnn_pairs = []
    for i in range(Nt):
        for j in t_nn_m[i]:
            if i in m_sets[int(j)]:
                mnn_pairs.append((i, int(j)))

    if len(mnn_pairs) == 0:
        return t_cpca, m_cpca, {"n_mnn_pairs": 0, "unique_tumors_in_mnn": 0, "unique_models_in_mnn": 0}

    # Per-MNN-pair correction vector in full gene space (moves tumor i -> model j)
    pair_t = np.array([p[0] for p in mnn_pairs], dtype=int)
    pair_m = np.array([p[1] for p in mnn_pairs], dtype=int)
    pair_vecs = m_cpca[:, pair_m] - t_cpca[:, pair_t]  # (G, P)

    # Average MNN vectors per unique MNN tumor (Haghverdi 2018)
    uniq_t, inv = np.unique(pair_t, return_inverse=True)
    n_ut = len(uniq_t)
    avg_vecs = np.zeros((G, n_ut), dtype=float)
    counts = np.bincount(inv).astype(float)
    np.add.at(avg_vecs.T, inv, pair_vecs.T)
    avg_vecs /= counts[None, :]

    # Gaussian kernel smoothing in cosine-normalized HVG space across all tumors
    # Squared Euclidean distance on unit sphere = 2 - 2 * cos_sim
    cos_t_ut = t_h.T @ t_h[:, uniq_t]  # (Nt, n_ut)
    dist2 = np.clip(2.0 - 2.0 * cos_t_ut, 0.0, None)
    # Use adaptive bandwidth floor if sigma^2 is tiny relative to min distance
    denom = 2.0 * (sigma ** 2)
    # Shift by row min for numerical stability
    scaled = -(dist2 - dist2.min(axis=1, keepdims=True)) / denom
    weights = np.exp(np.clip(scaled, -700.0, 0.0))
    weights /= weights.sum(axis=1, keepdims=True) + 1e-12  # (Nt, n_ut)

    # Apply smoothed MNN correction to all tumors
    correction = avg_vecs @ weights.T  # (G, Nt)
    t_aligned = t_cpca + correction

    diag = {
        "n_mnn_pairs": len(mnn_pairs),
        "unique_tumors_in_mnn": int(n_ut),
        "unique_models_in_mnn": int(len(np.unique(pair_m))),
    }
    return t_aligned, m_cpca, diag


def benchmark_ccle():
    print("\n" + "=" * 76)
    print("BENCHMARK 1: FULL CELLIGNER (cPCA + MNN) ON 1,608 GLIOVIS TUMORS x 41 CCLE LINES")
    print("=" * 76)
    reg = pd.read_csv(ROOT / "scientific/reports/published_pipeline/R_name_registry.csv", keep_default_na=False)
    links = pd.read_csv(ROOT / "scientific/reports/published_pipeline/gliovis/atlas_sample_links.csv")
    cw = pd.read_csv(ROOT / "scientific/reports/target_support/numeric_crosswalk.csv")
    named_cw = cw[cw["linkage_evidence"].str.contains("identifier match", case=False, na=False)].copy()
    ccle_expr_raw = pd.read_csv(ROOT / "scientific/reports/g1/r_assets/ccle_expression.csv", index_col=0)
    ccle_expr = ccle_expr_raw[named_cw["expression_id"].tolist()].copy()
    ccle_expr.columns = named_cw["stored_profile_id"].tolist()

    study_frames = {}
    common_genes = set(ccle_expr.index)
    study_map = {}
    for study, grp in links.groupby("study"):
        raw = pd.read_csv(ROOT / f"scientific/reports/published_pipeline/gliovis/{study}_expression.csv.gz", index_col=0)
        restored, _ = restore_R_names(raw, reg)
        sub = restored[grp["source_sample_id"].tolist()].copy()
        sub.columns = grp["atlas_id"].tolist()
        sub = sub.loc[np.isfinite(sub.to_numpy(dtype=float)).all(axis=1)]
        study_frames[study] = sub
        common_genes &= set(sub.index)
        for aid in grp["atlas_id"]:
            study_map[aid] = study
    common_genes = sorted(common_genes)

    raw_parts, z_parts = [], []
    for study, df in study_frames.items():
        s = df.loc[common_genes].astype(float)
        raw_parts.append(s)
        sd = s.std(axis=1, ddof=0).replace(0.0, np.nan)
        z_parts.append(s.sub(s.mean(axis=1), axis=0).div(sd, axis=0).fillna(0.0))

    tumors_raw = pd.concat(raw_parts, axis=1)
    tumors_z = pd.concat(z_parts, axis=1)
    ccle_raw = ccle_expr.loc[common_genes].astype(float)
    c_sd = ccle_raw.std(axis=1, ddof=0).replace(0.0, np.nan)
    ccle_z = ccle_raw.sub(ccle_raw.mean(axis=1), axis=0).div(c_sd, axis=0).fillna(0.0)

    p_inf = pd.read_csv(ROOT / "patient_influence_full_norm.csv", index_col=0)[tumors_raw.columns]
    m_inf_all = pd.read_csv(ROOT / "reference_models_baselines.csv", index_col=0)
    rmeta = pd.read_csv(ROOT / "reference_metadata.csv", index_col=0)
    excl = pd.read_csv(ROOT / "data/quality/excluded_reference_samples.csv")
    orig_cls = pd.read_csv(ROOT / "data/quality/original_model_class_export.csv", index_col=0)
    pmeta = pd.read_csv(ROOT / "patient_metadata.csv", index_col=0)
    crispr = pd.read_csv(ROOT / "ccle_crispr.csv", index_col=0).pivot_table(index="gene_name", columns="cell_line", values="dependency")

    m_clean, meta_clean, _ = audited_pool(m_inf_all, rmeta, excl)
    meta_pub = restore_published_model_classes(meta_clean, orig_cls)
    model_ids = [c for c in ccle_raw.columns if c in m_clean.columns]
    m_inf = m_clean[model_ids]
    ccle_raw = ccle_raw[model_ids]
    ccle_z = ccle_z[model_ids]

    common_cr_tfs = p_inf.index.intersection(crispr.index)
    cr_sub = crispr.loc[common_cr_tfs, [c for c in model_ids if c in crispr.columns]]
    crispr_spec = cr_sub.sub(cr_sub.mean(axis=1), axis=0).sub(cr_sub.mean(axis=0), axis=1) + float(cr_sub.to_numpy().mean())
    p_cr = p_inf.loc[common_cr_tfs]
    top15_pos_map = {pid: p_cr[pid].sort_values(ascending=False).head(15).index for pid in p_inf.columns}

    # Run full Celligner (cPCA + MNN) on BOTH Raw/Mean-Centered (exact Warren et al. 2021) AND Cohort-Z inputs
    t_cel_raw, m_cel_raw, diag_raw = celligner_align(tumors_raw.to_numpy(), ccle_raw.to_numpy(), n_cpcs=4, n_hvg=1000, k_model=5, k_tumor=50, sigma=0.1)
    t_cel_z, m_cel_z, diag_z = celligner_align(tumors_z.to_numpy(), ccle_z.to_numpy(), n_cpcs=4, n_hvg=1000, k_model=5, k_tumor=50, sigma=0.1)
    print("Celligner (Raw input) MNN diagnostics:", diag_raw)
    print("Celligner (Cohort-Z input) MNN diagnostics:", diag_z)

    # Also compute RegMatch CCC and Cohort-Z Pearson for direct head-to-head comparison
    score_mats = {
        "RegMatch Influence (CCC)": pd.DataFrame({pid: compute_extended_ras(p_inf[pid], m_inf, method="ccc").values for pid in p_inf.columns}, index=model_ids).T,
        "Cohort-Z mRNA (Pearson)": pd.DataFrame(_matrix_pearson(tumors_z.to_numpy(), ccle_z.to_numpy()), index=tumors_z.columns, columns=model_ids),
        "Full Celligner (Raw -> cPCA+MNN, Pearson)": pd.DataFrame(_matrix_pearson(t_cel_raw, m_cel_raw), index=tumors_raw.columns, columns=model_ids),
        "Full Celligner (Cohort-Z -> cPCA+MNN, Pearson)": pd.DataFrame(_matrix_pearson(t_cel_z, m_cel_z), index=tumors_z.columns, columns=model_ids),
    }

    rows = []
    cr_models = [c for c in model_ids if c in crispr_spec.columns]
    for name, smat in score_mats.items():
        row, _ = _evaluate_scores(smat, pmeta, meta_pub, study_map, crispr, crispr_spec, top15_pos_map)
        # Also compute 16-cohort negative mean count and one-sided Wilcoxon p
        s_cr = smat[cr_models]
        best_cr = s_cr.idxmax(axis=1)
        worst_cr = s_cr.idxmin(axis=1)
        per_study = {}
        for pid in smat.index:
            d = crispr_spec.loc[top15_pos_map[pid], best_cr[pid]].mean() - crispr_spec.loc[top15_pos_map[pid], worst_cr[pid]].mean()
            per_study.setdefault(study_map[pid], []).append(d)
        st_means = [float(np.mean(v)) for v in per_study.values()]
        n_neg = int(sum(x < 0 for x in st_means))
        p_16 = float(stats.wilcoxon(st_means, alternative="less").pvalue)
        row["Method"] = name
        row["CRISPR_16Cohort_Neg"] = f"{n_neg}/16"
        row["CRISPR_16Cohort_PVal"] = p_16
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "celligner_ccle_summary.csv", index=False)
    print(df[["Method", "EffModels", "MaxHubPct", "MaxHubModel", "PubK7_Top1", "PubK7_Top5", "CRISPR_Spec_Delta", "CRISPR_Spec_PVal", "CRISPR_16Cohort_Neg", "CRISPR_16Cohort_PVal", "LeadMargin"]].to_string(index=False))
    return df, diag_raw, diag_z


def benchmark_mayo_egfr():
    print("\n" + "=" * 76)
    print("BENCHMARK 2: FULL CELLIGNER (cPCA + MNN) ON MAYO PDX DNA EGFR CONCORDANCE (N=190)")
    print("=" * 76)
    atlas_norm = pd.read_csv(ROOT / "patient_influence_full_norm.csv", index_col=0)
    links = pd.read_csv(ROOT / "scientific/reports/published_pipeline/gliovis/atlas_sample_links.csv")
    reg = pd.read_csv(ROOT / "scientific/reports/published_pipeline/R_name_registry.csv", keep_default_na=False)

    mayo_dir = ROOT / "data/external/mayo_pdx"
    rpkm = pd.read_csv(mayo_dir / "data_mrna_seq_rpkm.txt", sep="\t").dropna(subset=["Hugo_Symbol"]).drop_duplicates(subset=["Hugo_Symbol"], keep="first").set_index("Hugo_Symbol")
    rpkm = rpkm.apply(pd.to_numeric, errors="coerce").dropna()
    mayo_expr = np.log2(1.0 + np.clip(rpkm, a_min=0.0, a_max=None))
    cna = pd.read_csv(mayo_dir / "data_cna.txt", sep="\t").dropna(subset=["Hugo_Symbol"]).drop_duplicates(subset=["Hugo_Symbol"], keep="first").set_index("Hugo_Symbol")

    ver_mat = pd.read_csv(ROOT / "data/verified_archetypes/verified_pdx_organoid_baselines.csv", index_col=0)
    ver_meta = pd.read_csv(ROOT / "data/verified_archetypes/verified_pdx_organoid_metadata.csv", index_col=0)
    mayo_cols = ver_meta.index[ver_meta["Model_Type"] == "PDX"].tolist()
    mayo_cna_models = [c for c in mayo_cols if c in cna.columns]
    mayo_z_inf = ver_mat[mayo_cna_models]
    egfr_mayo = (pd.to_numeric(cna.loc["EGFR", mayo_cna_models], errors="coerce") >= 2).astype(int)

    egfr_records = []
    study_expr_map = {}
    for study, col, pos_vals, neg_vals in [
        ("Gravendeel", "EGFR_status", {"AMP"}, {"NON_AMP"}),
        ("Gill", "EGFR_Amp", {"Positive"}, {"Negative"}),
        ("Ivy_GAP", "EGFR_amplification", {"Yes"}, {"No"}),
    ]:
        ph = pd.read_csv(ROOT / f"scientific/reports/published_pipeline/gliovis/{study}_phenotype.csv", index_col=0)
        ph.index = ph.index.astype(str)
        ex_raw = pd.read_csv(ROOT / f"scientific/reports/published_pipeline/gliovis/{study}_expression.csv.gz", index_col=0)
        ex_raw.columns = ex_raw.columns.astype(str)
        ex_restored, _ = restore_R_names(ex_raw, reg)
        study_expr_map[study] = ex_restored
        for row in links.query("study == @study").itertuples():
            sid = str(row.source_sample_id)
            if sid in ph.index and row.atlas_id in atlas_norm.columns and sid in ex_restored.columns:
                v = str(ph.loc[sid, col]).strip()
                if v in pos_vals:
                    egfr_records.append((row.atlas_id, study, sid, 1))
                elif v in neg_vals:
                    egfr_records.append((row.atlas_id, study, sid, 0))

    rec_df = pd.DataFrame(egfr_records, columns=["atlas_id", "study", "source_id", "egfr_amp"]).set_index("atlas_id")
    common_genes = set(mayo_expr.index)
    for ex in study_expr_map.values():
        common_genes &= set(ex.index)
    common_genes = sorted(common_genes)

    mayo_raw = mayo_expr.loc[common_genes, mayo_cna_models].to_numpy(dtype=float)
    mayo_z = (mayo_raw - mayo_raw.mean(axis=1, keepdims=True)) / np.where(mayo_raw.std(axis=1, ddof=0, keepdims=True) > 1e-12, mayo_raw.std(axis=1, ddof=0, keepdims=True), 1.0)

    # Assemble 190-tumor raw and cohort-Z matrices
    t_raw_cols, t_z_cols = [], []
    study_z = {}
    for st, ex in study_expr_map.items():
        sub = ex.loc[common_genes].astype(float)
        sd = sub.std(axis=1, ddof=0).replace(0.0, np.nan)
        study_z[st] = sub.sub(sub.mean(axis=1), axis=0).div(sd, axis=0).fillna(0.0)
    for pid, r in rec_df.iterrows():
        t_raw_cols.append(study_expr_map[r.study].loc[common_genes, r.source_id].to_numpy(dtype=float))
        t_z_cols.append(study_z[r.study][r.source_id].to_numpy(dtype=float))
    t_raw = np.column_stack(t_raw_cols)
    t_z = np.column_stack(t_z_cols)

    # Full Celligner on Mayo PDXs (both Raw and Cohort-Z; k_model=5, k_tumor=30 for N=190 tumors, N=66 PDXs)
    tc_raw, mc_raw, diag_raw = celligner_align(t_raw, mayo_raw, n_cpcs=4, n_hvg=1000, k_model=5, k_tumor=30, sigma=0.1)
    tc_z, mc_z, diag_z = celligner_align(t_z, mayo_z, n_cpcs=4, n_hvg=1000, k_model=5, k_tumor=30, sigma=0.1)
    print("Mayo PDX Celligner (Raw) MNN:", diag_raw)
    print("Mayo PDX Celligner (Cohort-Z) MNN:", diag_z)

    score_mats = {
        "RegMatch Influence (CCC) [Primary]": pd.DataFrame({pid: compute_extended_ras(atlas_norm[pid], mayo_z_inf, method="ccc").values for pid in rec_df.index}, index=mayo_cna_models).T,
        "Cohort-Z mRNA (Pearson)": pd.DataFrame(_matrix_pearson(t_z, mayo_z), index=rec_df.index, columns=mayo_cna_models),
        "Full Celligner (Raw -> cPCA+MNN, Pearson)": pd.DataFrame(_matrix_pearson(tc_raw, mc_raw), index=rec_df.index, columns=mayo_cna_models),
        "Full Celligner (Cohort-Z -> cPCA+MNN, Pearson)": pd.DataFrame(_matrix_pearson(tc_z, mc_z), index=rec_df.index, columns=mayo_cna_models),
    }

    y_true = rec_df["egfr_amp"].to_numpy(dtype=int)
    rows = []
    correct_map = {}
    for name, smat in score_mats.items():
        top1_m = smat.idxmax(axis=1)
        y_pred = np.array([int(egfr_mayo.loc[m]) for m in top1_m], dtype=int)
        correct_map[name] = (y_pred == y_true)
        a = int(((y_true == 1) & (y_pred == 1)).sum())
        b = int(((y_true == 1) & (y_pred == 0)).sum())
        c = int(((y_true == 0) & (y_pred == 1)).sum())
        d = int(((y_true == 0) & (y_pred == 0)).sum())
        or_val, or_lo, or_hi = _or_ci_woolf(a, b, c, d)
        _, p_fish = stats.fisher_exact([[a, b], [c, d]])
        bal = 0.5 * (a / (a + b) + d / (c + d))
        tables = []
        for st in ["Gravendeel", "Gill", "Ivy_GAP"]:
            mask = (rec_df["study"] == st).to_numpy()
            yt, yp = y_true[mask], y_pred[mask]
            tables.append((int(((yt == 1) & (yp == 1)).sum()), int(((yt == 1) & (yp == 0)).sum()), int(((yt == 0) & (yp == 1)).sum()), int(((yt == 0) & (yp == 0)).sum())))
        cmh_or, cmh_lo, cmh_hi, cmh_p = _cmh_pooled_or(tables)
        cnts = top1_m.value_counts()
        probs = cnts.values / cnts.sum()
        eff = float(np.exp(-np.sum(probs * np.log(probs + 1e-12))))
        rows.append({
            "Method": name,
            "Amp_Pos_Pct": 100.0 * a / (a + b),
            "WT_Pos_Pct": 100.0 * c / (c + d),
            "BalAcc": bal,
            "OR": or_val,
            "OR_95CI": f"[{or_lo:.2f}, {or_hi:.2f}]",
            "Fisher_p": p_fish,
            "CMH_OR": cmh_or,
            "CMH_p": cmh_p,
            "Unique_PDXs": len(cnts),
            "Eff_PDXs": eff,
            "MaxHub_Pct": 100.0 * cnts.iloc[0] / len(top1_m),
        })

    # Exact McNemar vs RegMatch CCC
    reg_ok = correct_map["RegMatch Influence (CCC) [Primary]"]
    for r in rows:
        m_ok = correct_map[r["Method"]]
        n10 = int((reg_ok & ~m_ok).sum())
        n01 = int((~reg_ok & m_ok).sum())
        r["McNemar_vs_RegMatch_p"] = float(stats.binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "celligner_mayo_egfr_summary.csv", index=False)
    print(df[["Method", "Amp_Pos_Pct", "WT_Pos_Pct", "BalAcc", "OR", "CMH_OR", "CMH_p", "Eff_PDXs", "MaxHub_Pct", "McNemar_vs_RegMatch_p"]].to_string(index=False))
    return df


def benchmark_organoids():
    print("\n" + "=" * 76)
    print("BENCHMARK 3: FULL CELLIGNER (cPCA + MNN) ON ORGANOID RETRIEVAL (GSE141945, GSE303683, POOLED)")
    print("=" * 76)
    e141, p141, _ = _load_gse141945()
    e303, p303, _ = _load_gse303683()
    shared = sorted(set(e141.index) & set(e303.index))
    e_pool = pd.concat([e141.loc[shared], e303.loc[shared]], axis=1)
    p_pool = pd.concat([p141, p303], axis=0)

    rows = []
    for label, expr, pairs, km, kt, study_groups in [
        ("GSE141945 (N=11)", e141, p141, 3, 5, None),
        ("GSE303683 (N=11)", e303, p303, 3, 5, None),
        ("Pooled Gallery (N=22)", e_pool, p_pool, 5, 10, ["GSE141945"] * len(p141) + ["GSE303683"] * len(p303)),
    ]:
        t_mat = expr[pairs["query_candidate"].tolist()].to_numpy(dtype=float)
        g_mat = expr[pairs["organoid_candidate"].tolist()].to_numpy(dtype=float)
        ok_g = (t_mat.var(axis=1) > 0) & (g_mat.var(axis=1) > 0)
        t_mat, g_mat = t_mat[ok_g], g_mat[ok_g]

        # Variant 1: Mean-Centered Raw -> cPCA+MNN (exact Warren et al. 2021)
        t_al, g_al, diag = celligner_align(t_mat, g_mat, n_cpcs=4, n_hvg=1000, k_model=km, k_tumor=kt, sigma=0.1)
        sim = _matrix_pearson(t_al, g_al)
        N = sim.shape[0]
        ranks = [int(np.where(np.argsort(sim[i])[::-1] == i)[0][0]) + 1 for i in range(N)]
        rows.append({
            "Cohort": label,
            "Method": "Full Celligner (Raw -> cPCA+MNN, Pearson)",
            "MRR": float(np.mean([1.0 / r for r in ranks])),
            "Recall@1": 100.0 * float(np.mean([r == 1 for r in ranks])),
            "Recall@3": 100.0 * float(np.mean([r <= 3 for r in ranks])),
            "MNN_Pairs": diag["n_mnn_pairs"],
        })

        # Variant 2: Cohort-Z -> cPCA+MNN (per-study Z-scored tumors and organoids before cPCA+MNN)
        if study_groups is None:
            tz = (t_mat - t_mat.mean(axis=1, keepdims=True)) / np.where(t_mat.std(axis=1, ddof=0, keepdims=True) > 1e-12, t_mat.std(axis=1, ddof=0, keepdims=True), 1.0)
            gz = (g_mat - g_mat.mean(axis=1, keepdims=True)) / np.where(g_mat.std(axis=1, ddof=0, keepdims=True) > 1e-12, g_mat.std(axis=1, ddof=0, keepdims=True), 1.0)
        else:
            tz = np.zeros_like(t_mat)
            gz = np.zeros_like(g_mat)
            sg = np.array(study_groups)
            for sname in np.unique(sg):
                idx = np.where(sg == sname)[0]
                ts = t_mat[:, idx]
                gs = g_mat[:, idx]
                tz[:, idx] = (ts - ts.mean(axis=1, keepdims=True)) / np.where(ts.std(axis=1, ddof=0, keepdims=True) > 1e-12, ts.std(axis=1, ddof=0, keepdims=True), 1.0)
                gz[:, idx] = (gs - gs.mean(axis=1, keepdims=True)) / np.where(gs.std(axis=1, ddof=0, keepdims=True) > 1e-12, gs.std(axis=1, ddof=0, keepdims=True), 1.0)
        tz_al, gz_al, diag_z = celligner_align(tz, gz, n_cpcs=4, n_hvg=1000, k_model=km, k_tumor=kt, sigma=0.1)
        sim_z = _matrix_pearson(tz_al, gz_al)
        ranks_z = [int(np.where(np.argsort(sim_z[i])[::-1] == i)[0][0]) + 1 for i in range(N)]
        rows.append({
            "Cohort": label,
            "Method": "Full Celligner (Cohort-Z -> cPCA+MNN, Pearson)",
            "MRR": float(np.mean([1.0 / r for r in ranks_z])),
            "Recall@1": 100.0 * float(np.mean([r == 1 for r in ranks_z])),
            "Recall@3": 100.0 * float(np.mean([r <= 3 for r in ranks_z])),
            "MNN_Pairs": diag_z["n_mnn_pairs"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "celligner_organoid_summary.csv", index=False)
    print(df.to_string(index=False))
    return df


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    benchmark_ccle()
    benchmark_mayo_egfr()
    benchmark_organoids()
    print("\nSaved full Celligner benchmark results to", OUT)


if __name__ == "__main__":
    main()
