"""Unified 119-Model Panel Comparability Evaluation for RegMatch.

Audits whether combining 42 published-space CCLE cell lines, 66 reconstructed Mayo Clinic
PDXs, and 11 reconstructed GSE141945 2-week GBOs in a single candidate pool preserves
comparable CCC scores and stable relative rankings.

Strictly does NOT touch or tune on external evaluation cohort GSE303683.
Outputs numerical CSVs and JSON summary to scientific/reports/unified_panel_audit/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scientific.scripts.run_development_retrieval import influence, signed_targets
from scientific.scripts.run_locked_organoid_benchmark import _load_gse141945
from workflow_extensions import (
    audited_pool,
    compute_ccc_decomposition,
    compute_extended_ras,
    load_verified_archetype_extension,
)

OUT = ROOT / "scientific/reports/unified_panel_audit"


def _signed_targets_min(edges: pd.DataFrame, genes, regulators, min_per_side: int = 2):
    location = {gene: idx for idx, gene in enumerate(genes)}
    tmap = {}
    for reg, grp in edges[edges["regulator"].isin(regulators)].groupby("regulator"):
        pos = [location[g] for g in sorted(set(grp.loc[grp["sign"] == 1, "target"])) if g in location]
        neg = [location[g] for g in sorted(set(grp.loc[grp["sign"] == -1, "target"])) if g in location]
        if min(len(pos), len(neg)) >= min_per_side and max(len(pos), len(neg)) >= 2:
            tmap[reg] = (pos, neg)
    return tmap


def _influence_flex(expression: pd.DataFrame, targets: dict) -> pd.DataFrame:
    values = expression.to_numpy(dtype=float)
    rows = {}
    for tf, (up, down) in targets.items():
        a, b = values[up], values[down]
        va = a.var(axis=0, ddof=1) / len(a) if len(a) >= 2 else np.zeros(values.shape[1])
        vb = b.var(axis=0, ddof=1) / len(b) if len(b) >= 2 else np.zeros(values.shape[1])
        variance = va + vb
        rows[tf] = np.divide(
            a.mean(axis=0) - b.mean(axis=0),
            np.sqrt(variance),
            out=np.full(values.shape[1], np.nan),
            where=variance > 0,
        )
    return pd.DataFrame.from_dict(rows, orient="index", columns=expression.columns)


def _reconstruct_like_mayo(expr_df: pd.DataFrame, edges: pd.DataFrame, atlas_raw: pd.DataFrame, min_per_side: int = 2):
    """Exact same reconstruction pipeline used in analyze_mayo_pdx_archetypes.py."""
    centered = expr_df.sub(expr_df.mean(axis=1), axis=0)
    tmap = _signed_targets_min(edges, centered.index, atlas_raw.index, min_per_side=min_per_side)
    act = influence(centered, tmap) if min_per_side >= 2 else _influence_flex(centered, tmap)
    measured_tfs = sorted(act.index[act.notna().all(axis=1)].tolist())
    missing_tfs = sorted(set(atlas_raw.index) - set(measured_tfs))
    atlas_med = atlas_raw.median(axis=1)
    act_full = act.reindex(atlas_raw.index)
    for tf in act_full.index:
        act_full.loc[tf] = act_full.loc[tf].fillna(atlas_med.loc[tf])
    mu_a = atlas_raw.mean(axis=1)
    sd_a = atlas_raw.std(axis=1, ddof=0)
    act_z = act_full.sub(mu_a, axis=0).div(sd_a, axis=0)
    return act_full, act_z, measured_tfs, missing_tfs


def _score_matrix(patients: pd.DataFrame, models: pd.DataFrame, method: str = "ccc", drift_axis=None) -> pd.DataFrame:
    """Compute (n_patients x n_models) score matrix."""
    P = patients.to_numpy(dtype=float)  # (R, Np)
    C = models.loc[patients.index].to_numpy(dtype=float)  # (R, Nm)
    if method == "ccc":
        mp = P.mean(axis=0, keepdims=True)
        mc = C.mean(axis=0, keepdims=True)
        vp = P.var(axis=0, keepdims=True)
        vc = C.var(axis=0, keepdims=True)
        Pc = P - mp
        Cc = C - mc
        cov = (Pc.T @ Cc) / P.shape[0]
        scores = (2.0 * cov) / (vp.T + vc + (mp.T - mc) ** 2 + 1e-9)
        return pd.DataFrame(scores, index=patients.columns, columns=models.columns)
    if method == "pearson":
        Pc = P - P.mean(axis=0, keepdims=True)
        Cc = C - C.mean(axis=0, keepdims=True)
        np_ = np.linalg.norm(Pc, axis=0, keepdims=True)
        nc_ = np.linalg.norm(Cc, axis=0, keepdims=True)
        scores = (Pc.T @ Cc) / (np_.T * nc_ + 1e-9)
        return pd.DataFrame(scores, index=patients.columns, columns=models.columns)
    if method == "cb":
        mp = P.mean(axis=0, keepdims=True)
        mc = C.mean(axis=0, keepdims=True)
        sp = P.std(axis=0, keepdims=True)
        sc = C.std(axis=0, keepdims=True)
        cb = (2.0 * sp.T * sc) / (sp.T ** 2 + sc ** 2 + (mp.T - mc) ** 2 + 1e-9)
        return pd.DataFrame(cb, index=patients.columns, columns=models.columns)
    # Fallback to workflow_extensions for other methods
    rows = {
        pid: compute_extended_ras(patients[pid], models, method=method, drift_axis=drift_axis).values
        for pid in patients.columns
    }
    return pd.DataFrame(rows, index=models.columns).T


def _ranking_agreement(base_scores: pd.DataFrame, alt_scores: pd.DataFrame) -> dict:
    common_cols = [c for c in base_scores.columns if c in alt_scores.columns]
    B = base_scores[common_cols].to_numpy(dtype=float)
    A = alt_scores[common_cols].to_numpy(dtype=float)
    rhos = []
    top1_agree = 0
    top5_jacc = []
    for i in range(B.shape[0]):
        r, _ = stats.spearmanr(B[i], A[i])
        rhos.append(float(r))
        ob = np.argsort(-B[i])
        oa = np.argsort(-A[i])
        if ob[0] == oa[0]:
            top1_agree += 1
        s1, s2 = set(ob[:5]), set(oa[:5])
        top5_jacc.append(len(s1 & s2) / len(s1 | s2))
    return {
        "n_patients": int(B.shape[0]),
        "n_models": len(common_cols),
        "median_spearman_rho": float(np.median(rhos)),
        "iqr_spearman_rho": [float(np.percentile(rhos, 25)), float(np.percentile(rhos, 75))],
        "top1_agreement": float(top1_agree / B.shape[0]),
        "mean_top5_jaccard": float(np.mean(top5_jacc)),
    }


def _panel_top_k_shares(scores: pd.DataFrame, meta: pd.DataFrame) -> dict:
    mtypes = meta.loc[scores.columns, "Model_Type"]
    top1_idx = scores.idxmax(axis=1)
    top1_types = mtypes.loc[top1_idx].value_counts(normalize=True).to_dict()
    top5_counts = {}
    for pid in scores.index:
        t5 = scores.loc[pid].nlargest(5).index
        for mt in mtypes.loc[t5]:
            top5_counts[mt] = top5_counts.get(mt, 0) + 1
    total_t5 = len(scores) * 5
    top5_types = {k: v / total_t5 for k, v in top5_counts.items()}
    # Effective models & max hub
    vc = top1_idx.value_counts()
    p = vc / vc.sum()
    eff_models = float(np.exp(-(p * np.log(p)).sum()))
    max_hub = float(p.max())
    max_hub_model = str(p.idxmax())
    return {
        "top1_shares": {k: float(v) for k, v in top1_types.items()},
        "top5_shares": {k: float(v) for k, v in top5_types.items()},
        "eff_models": eff_models,
        "max_hub": max_hub,
        "max_hub_model": max_hub_model,
        "max_hub_type": str(mtypes.loc[max_hub_model]),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    atlas_raw = pd.read_csv(ROOT / "patient_influence_full.csv", index_col=0)
    atlas_norm = pd.read_csv(ROOT / "patient_influence_full_norm.csv", index_col=0)
    edges = pd.read_csv(ROOT / "scientific/reports/g1/r_assets/network_edges.csv")

    # Load exact app unified 119-model pool
    m_all = pd.read_csv(ROOT / "reference_models_baselines.csv", index_col=0)
    rmeta = pd.read_csv(ROOT / "reference_metadata.csv", index_col=0)
    excl = pd.read_csv(ROOT / "data/quality/excluded_reference_samples.csv")
    ccle_pub_z, ccle_meta, _ = audited_pool(m_all, rmeta, excl)
    ccle_pub_z = ccle_pub_z.loc[atlas_norm.index]
    unified_z, unified_meta, ext_counts = load_verified_archetype_extension(ROOT, ccle_pub_z, ccle_meta)
    assert unified_z.shape == (539, 119), f"Unexpected unified shape {unified_z.shape}"

    pdx_cols = unified_meta.index[unified_meta["Model_Type"] == "PDX"].tolist()
    gbo_cols = unified_meta.index[unified_meta["Model_Type"] == "Organoid"].tolist()
    ccle_cols = unified_meta.index[unified_meta["Model_Type"] == "Cell Line"].tolist()

    # Load raw expression for CCLE (41 verified), Mayo PDX (66), GSE141945 GBO (11)
    ccle_expr = pd.read_csv(ROOT / "scientific/reports/g1/r_assets/ccle_expression.csv", index_col=0)
    # Match verified 41 CCLE column names
    ccle_expr_cols = [c for c in ccle_cols if c in ccle_expr.columns]
    ccle_expr_41 = ccle_expr[ccle_expr_cols].apply(pd.to_numeric, errors="coerce").dropna()

    mayo_dir = ROOT / "data/external/mayo_pdx"
    rpkm = pd.read_csv(mayo_dir / "data_mrna_seq_rpkm.txt", sep="\t")
    rpkm = rpkm.dropna(subset=["Hugo_Symbol"]).drop_duplicates(subset=["Hugo_Symbol"], keep="first").set_index("Hugo_Symbol")
    rpkm = rpkm.apply(pd.to_numeric, errors="coerce").dropna()
    mayo_expr = np.log2(1.0 + np.clip(rpkm, a_min=0.0, a_max=None))[pdx_cols]

    expr_141, pairs_141, _ = _load_gse141945()
    gbo_expr = expr_141[gbo_cols]

    # Reconstruct all 3 panels under IDENTICAL pipeline (_reconstruct_like_mayo, min_per_side=2)
    ccle_rec_raw, ccle_rec_z, ccle_meas_tfs, ccle_miss_tfs = _reconstruct_like_mayo(ccle_expr_41, edges, atlas_raw, min_per_side=2)
    ccle_rec1_raw, ccle_rec1_z, ccle_meas1_tfs, _ = _reconstruct_like_mayo(ccle_expr_41, edges, atlas_raw, min_per_side=1)
    mayo_rec_raw, mayo_rec_z, mayo_meas_tfs, mayo_miss_tfs = _reconstruct_like_mayo(mayo_expr, edges, atlas_raw, min_per_side=2)
    gbo_rec_raw, gbo_rec_z, gbo_meas_tfs, gbo_miss_tfs = _reconstruct_like_mayo(gbo_expr, edges, atlas_raw, min_per_side=2)

    # Verify reconstructed mayo & gbo exactly match shipped unified_z files
    mayo_max_diff = float((mayo_rec_z - unified_z[pdx_cols]).abs().max().max())
    gbo_max_diff = float((gbo_rec_z - unified_z[gbo_cols]).abs().max().max())
    assert mayo_max_diff < 1e-9 and gbo_max_diff < 1e-9, f"Shipped mismatch: {mayo_max_diff}, {gbo_max_diff}"

    common_measured_tfs = sorted(set(ccle_meas_tfs) & set(mayo_meas_tfs) & set(gbo_meas_tfs))
    common_pdx_gbo_tfs = sorted(set(mayo_meas_tfs) & set(gbo_meas_tfs))

    # ------------------------------------------------------------------
    # 1. Profile scale, offset, and median-fill diagnostics
    # ------------------------------------------------------------------
    atlas_med_z = (atlas_raw.median(axis=1) - atlas_raw.mean(axis=1)) / atlas_raw.std(axis=1, ddof=0)
    patient_sd_med = float(atlas_norm.std(axis=0, ddof=0).median())

    panel_stats_rows = []
    for name, mat, meas_list in [
        ("Atlas Patients (Published, N=1612)", atlas_norm, list(atlas_norm.index)),
        ("CCLE Cell Lines (Published, N=42)", ccle_pub_z, list(atlas_norm.index)),
        ("CCLE Cell Lines (Reconstructed min>=2, N=41)", ccle_rec_z, ccle_meas_tfs),
        ("CCLE Cell Lines (Reconstructed min>=1, N=41)", ccle_rec1_z, ccle_meas1_tfs),
        ("Mayo Clinic PDX (Reconstructed, N=66)", unified_z[pdx_cols], mayo_meas_tfs),
        ("GSE141945 GBO (Reconstructed, N=11)", unified_z[gbo_cols], gbo_meas_tfs),
    ]:
        col_means = mat.mean(axis=0)
        col_sds = mat.std(axis=0, ddof=0)
        meas_sds = mat.loc[meas_list].std(axis=0, ddof=0)
        miss = sorted(set(atlas_norm.index) - set(meas_list))
        miss_abs_z = float(atlas_med_z.loc[miss].abs().mean()) if miss else 0.0
        panel_stats_rows.append({
            "Panel": name,
            "N_Samples": mat.shape[1],
            "Measured_TFs": len(meas_list),
            "Filled_TFs": len(miss),
            "Median_Profile_Mean_Z": float(col_means.median()),
            "IQR_Profile_Mean_Z": f"[{col_means.quantile(0.25):.3f}, {col_means.quantile(0.75):.3f}]",
            "Median_Profile_SD_Z": float(col_sds.median()),
            "Median_MeasuredOnly_SD_Z": float(meas_sds.median()),
            "SD_Ratio_vs_Atlas": float(col_sds.median() / patient_sd_med),
            "SD_Ratio_MeasuredOnly": float(meas_sds.median() / patient_sd_med),
            "Mean_Abs_Filled_TF_Z": miss_abs_z,
        })
    panel_stats_df = pd.DataFrame(panel_stats_rows)
    panel_stats_df.to_csv(OUT / "panel_distribution_diagnostics.csv", index=False)

    # ------------------------------------------------------------------
    # 2. Patient-to-Model CCC, Pearson (rho), and Cb distributions (1,612 x 119)
    # ------------------------------------------------------------------
    ccc_119 = _score_matrix(atlas_norm, unified_z, "ccc")
    rho_119 = _score_matrix(atlas_norm, unified_z, "pearson")
    cb_119 = _score_matrix(atlas_norm, unified_z, "cb")

    dist_rows = []
    for label, cols in [("Cell Line (Published, N=42)", ccle_cols), ("PDX (Reconstructed, N=66)", pdx_cols), ("Organoid (Reconstructed, N=11)", gbo_cols)]:
        c_sub = ccc_119[cols].to_numpy()
        r_sub = rho_119[cols].to_numpy()
        b_sub = cb_119[cols].to_numpy()
        dist_rows.append({
            "Panel": label,
            "AllPairs_CCC_Median": float(np.median(c_sub)),
            "AllPairs_CCC_IQR": f"[{np.percentile(c_sub, 25):.3f}, {np.percentile(c_sub, 75):.3f}]",
            "AllPairs_CCC_P95": float(np.percentile(c_sub, 95)),
            "PatientMax_CCC_Median": float(np.median(c_sub.max(axis=1))),
            "AllPairs_Rho_Median": float(np.median(r_sub)),
            "AllPairs_Rho_P95": float(np.percentile(r_sub, 95)),
            "PatientMax_Rho_Median": float(np.median(r_sub.max(axis=1))),
            "AllPairs_Cb_Median": float(np.median(b_sub)),
            "AllPairs_Cb_IQR": f"[{np.percentile(b_sub, 25):.3f}, {np.percentile(b_sub, 75):.3f}]",
        })
    # Also compute same on Reconstructed CCLE (N=41) to check if SD/Cb is biology vs pipeline!
    ccc_ccle_rec = _score_matrix(atlas_norm, ccle_rec_z, "ccc").to_numpy()
    rho_ccle_rec = _score_matrix(atlas_norm, ccle_rec_z, "pearson").to_numpy()
    cb_ccle_rec = _score_matrix(atlas_norm, ccle_rec_z, "cb").to_numpy()
    dist_rows.append({
        "Panel": "Cell Line (Reconstructed min>=2, N=41)",
        "AllPairs_CCC_Median": float(np.median(ccc_ccle_rec)),
        "AllPairs_CCC_IQR": f"[{np.percentile(ccc_ccle_rec, 25):.3f}, {np.percentile(ccc_ccle_rec, 75):.3f}]",
        "AllPairs_CCC_P95": float(np.percentile(ccc_ccle_rec, 95)),
        "PatientMax_CCC_Median": float(np.median(ccc_ccle_rec.max(axis=1))),
        "AllPairs_Rho_Median": float(np.median(rho_ccle_rec)),
        "AllPairs_Rho_P95": float(np.percentile(rho_ccle_rec, 95)),
        "PatientMax_Rho_Median": float(np.median(rho_ccle_rec.max(axis=1))),
        "AllPairs_Cb_Median": float(np.median(cb_ccle_rec)),
        "AllPairs_Cb_IQR": f"[{np.percentile(cb_ccle_rec, 25):.3f}, {np.percentile(cb_ccle_rec, 75):.3f}]",
    })
    dist_df = pd.DataFrame(dist_rows)
    dist_df.to_csv(OUT / "cross_panel_score_distributions.csv", index=False)

    # ------------------------------------------------------------------
    # 3. Top-K Dominance Across Metrics & Size-Matched Subsampling
    # ------------------------------------------------------------------
    drift_119 = unified_z.mean(axis=1) - atlas_norm.mean(axis=1)
    metric_dom_rows = []
    metric_scores = {"ccc": ccc_119, "pearson": rho_119}
    for m in ["spearman", "cosine", "salience_weighted", "culture_debiased", "euclidean"]:
        metric_scores[m] = _score_matrix(atlas_norm, unified_z, m, drift_axis=drift_119)

    for m, sc in metric_scores.items():
        sh = _panel_top_k_shares(sc, unified_meta)
        metric_dom_rows.append({
            "Metric": m,
            "Top1_CCLE_Pct": 100.0 * sh["top1_shares"].get("Cell Line", 0.0),
            "Top1_PDX_Pct": 100.0 * sh["top1_shares"].get("PDX", 0.0),
            "Top1_GBO_Pct": 100.0 * sh["top1_shares"].get("Organoid", 0.0),
            "Top5_CCLE_Pct": 100.0 * sh["top5_shares"].get("Cell Line", 0.0),
            "Top5_PDX_Pct": 100.0 * sh["top5_shares"].get("PDX", 0.0),
            "Top5_GBO_Pct": 100.0 * sh["top5_shares"].get("Organoid", 0.0),
            "Eff_Models_119": sh["eff_models"],
            "Max_Hub_Pct": 100.0 * sh["max_hub"],
            "Max_Hub_Model": f"{sh['max_hub_model']} ({sh['max_hub_type']})",
        })
    metric_dom_df = pd.DataFrame(metric_dom_rows)
    metric_dom_df.to_csv(OUT / "unified_panel_dominance_by_metric.csv", index=False)

    # Size-matched (11 CCLE + 11 PDX + 11 GBO, 200 subsamples) under CCC vs Pearson
    rng = np.random.default_rng(2026)
    sm_results = {}
    for m_name, sc in [("ccc", ccc_119), ("pearson", rho_119), ("spearman", metric_scores["spearman"])]:
        shares_c, shares_p, shares_g = [], [], []
        for _ in range(200):
            sub_c = rng.choice(ccle_cols, size=11, replace=False).tolist()
            sub_p = rng.choice(pdx_cols, size=11, replace=False).tolist()
            sub_cols = sub_c + sub_p + gbo_cols
            top1 = sc[sub_cols].idxmax(axis=1)
            mt = unified_meta.loc[top1, "Model_Type"].value_counts(normalize=True)
            shares_c.append(mt.get("Cell Line", 0.0))
            shares_p.append(mt.get("PDX", 0.0))
            shares_g.append(mt.get("Organoid", 0.0))
        sm_results[m_name] = {
            "CCLE_mean_pct": float(100 * np.mean(shares_c)),
            "PDX_mean_pct": float(100 * np.mean(shares_p)),
            "GBO_mean_pct": float(100 * np.mean(shares_g)),
        }

    # ------------------------------------------------------------------
    # 4. Sensitivity of Unified Rankings to Normalization & Missing-Feature Treatments
    # ------------------------------------------------------------------
    sens_rows = []

    # Variant A: Strict common measured TFs across PDX & GBO (499 TFs? exact len(common_pdx_gbo_tfs)), ZERO imputation
    ccc_common = _score_matrix(atlas_norm.loc[common_pdx_gbo_tfs], unified_z.loc[common_pdx_gbo_tfs], "ccc")
    ag_a = _ranking_agreement(ccc_119, ccc_common)
    sh_a = _panel_top_k_shares(ccc_common, unified_meta)
    sens_rows.append({"Variant": f"Common Measured TFs Only ({len(common_pdx_gbo_tfs)} TFs, no fill)", **ag_a,
                      "Top1_CCLE_Pct": 100 * sh_a["top1_shares"].get("Cell Line", 0.0),
                      "Top1_PDX_Pct": 100 * sh_a["top1_shares"].get("PDX", 0.0),
                      "Top1_GBO_Pct": 100 * sh_a["top1_shares"].get("Organoid", 0.0)})

    # Variant B: Zero-fill in Z-space for missing PDX/GBO TFs (instead of atlas-raw-median fill)
    unified_z_zero = unified_z.copy()
    unified_z_zero.loc[mayo_miss_tfs, pdx_cols] = 0.0
    unified_z_zero.loc[gbo_miss_tfs, gbo_cols] = 0.0
    ccc_zero = _score_matrix(atlas_norm, unified_z_zero, "ccc")
    ag_b = _ranking_agreement(ccc_119, ccc_zero)
    sh_b = _panel_top_k_shares(ccc_zero, unified_meta)
    sens_rows.append({"Variant": "Zero-Fill Missing TFs in Z-Space (539 TFs)", **ag_b,
                      "Top1_CCLE_Pct": 100 * sh_b["top1_shares"].get("Cell Line", 0.0),
                      "Top1_PDX_Pct": 100 * sh_b["top1_shares"].get("PDX", 0.0),
                      "Top1_GBO_Pct": 100 * sh_b["top1_shares"].get("Organoid", 0.0)})

    # Variant C: Sample-wise Z-standardization of every model (equalizes SD ratio to 1.0x across panels -> tests Cb removal!)
    unified_sample_z = unified_z.sub(unified_z.mean(axis=0), axis=1).div(unified_z.std(axis=0, ddof=0), axis=1)
    # Rescale each model to atlas patient median SD (matches amplitude without changing panel correlation)
    unified_sdmatched = unified_sample_z * patient_sd_med
    ccc_sdmatch = _score_matrix(atlas_norm, unified_sdmatched, "ccc")
    ag_c = _ranking_agreement(ccc_119, ccc_sdmatch)
    sh_c = _panel_top_k_shares(ccc_sdmatch, unified_meta)
    sens_rows.append({"Variant": "Equalized Model Dispersion (SD matched to Atlas; removes Cb gap)", **ag_c,
                      "Top1_CCLE_Pct": 100 * sh_c["top1_shares"].get("Cell Line", 0.0),
                      "Top1_PDX_Pct": 100 * sh_c["top1_shares"].get("PDX", 0.0),
                      "Top1_GBO_Pct": 100 * sh_c["top1_shares"].get("Organoid", 0.0)})

    # Variant D: Within-panel gene-wise Z-standardization of TF influences (each panel centered & scaled by its own mean/SD)
    unified_within_panel = pd.concat([
        unified_z[ccle_cols].sub(unified_z[ccle_cols].mean(axis=1), axis=0).div(unified_z[ccle_cols].std(axis=1, ddof=0).replace(0, np.nan), axis=0).fillna(0.0),
        unified_z[pdx_cols].sub(unified_z[pdx_cols].mean(axis=1), axis=0).div(unified_z[pdx_cols].std(axis=1, ddof=0).replace(0, np.nan), axis=0).fillna(0.0),
        unified_z[gbo_cols].sub(unified_z[gbo_cols].mean(axis=1), axis=0).div(unified_z[gbo_cols].std(axis=1, ddof=0).replace(0, np.nan), axis=0).fillna(0.0),
    ], axis=1)
    ccc_within = _score_matrix(atlas_norm, unified_within_panel, "ccc")
    ag_d = _ranking_agreement(ccc_119, ccc_within)
    sh_d = _panel_top_k_shares(ccc_within, unified_meta)
    sens_rows.append({"Variant": "Within-Panel TF Z-Standardization (539 TFs)", **ag_d,
                      "Top1_CCLE_Pct": 100 * sh_d["top1_shares"].get("Cell Line", 0.0),
                      "Top1_PDX_Pct": 100 * sh_d["top1_shares"].get("PDX", 0.0),
                      "Top1_GBO_Pct": 100 * sh_d["top1_shares"].get("Organoid", 0.0)})

    # Variant E: Uniform Reconstructed Pipeline for ALL 3 Panels (swap published 41 CCLE -> reconstructed 41 CCLE, N=118)
    cols_118 = ccle_expr_cols + pdx_cols + gbo_cols
    unified_all_rec_118 = pd.concat([ccle_rec_z[ccle_expr_cols], unified_z[pdx_cols], unified_z[gbo_cols]], axis=1)
    ccc_all_rec_118 = _score_matrix(atlas_norm, unified_all_rec_118, "ccc")
    ag_e = _ranking_agreement(ccc_119[cols_118], ccc_all_rec_118)
    sh_e = _panel_top_k_shares(ccc_all_rec_118, unified_meta)
    sens_rows.append({"Variant": "Uniform Reconstructed Pipeline All 3 Panels (41 CCLE rec + 66 PDX + 11 GBO)", **ag_e,
                      "Top1_CCLE_Pct": 100 * sh_e["top1_shares"].get("Cell Line", 0.0),
                      "Top1_PDX_Pct": 100 * sh_e["top1_shares"].get("PDX", 0.0),
                      "Top1_GBO_Pct": 100 * sh_e["top1_shares"].get("Organoid", 0.0)})

    # Variant F: Uniform Reconstructed Pipeline + Common Measured TFs Only (zero imputation, all 3 panels same code!)
    ccc_all_rec_common = _score_matrix(atlas_norm.loc[common_measured_tfs], unified_all_rec_118.loc[common_measured_tfs], "ccc")
    ag_f = _ranking_agreement(ccc_119[cols_118], ccc_all_rec_common)
    sh_f = _panel_top_k_shares(ccc_all_rec_common, unified_meta)
    sens_rows.append({"Variant": f"Uniform Reconstructed + Common Measured TFs Only ({len(common_measured_tfs)} TFs)", **ag_f,
                      "Top1_CCLE_Pct": 100 * sh_f["top1_shares"].get("Cell Line", 0.0),
                      "Top1_PDX_Pct": 100 * sh_f["top1_shares"].get("PDX", 0.0),
                      "Top1_GBO_Pct": 100 * sh_f["top1_shares"].get("Organoid", 0.0)})

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(OUT / "unified_sensitivity_analysis.csv", index=False)

    # ------------------------------------------------------------------
    # 5. Direct Published vs Reconstructed Comparison on 41 CCLE Lines
    # ------------------------------------------------------------------
    ccle_pub_41 = ccle_pub_z[ccle_expr_cols]
    direct_rows = []
    for label, rec_mat, meas in [
        ("Reconstructed CCLE (min>=2, atlas-med fill)", ccle_rec_z[ccle_expr_cols], ccle_meas_tfs),
        ("Reconstructed CCLE (min>=1, atlas-med fill)", ccle_rec1_z[ccle_expr_cols], ccle_meas1_tfs),
    ]:
        # Per-model correlation & MAE against published CCLE baselines
        mod_r, mod_ccc, mod_mae = [], [], []
        for c in ccle_expr_cols:
            a = ccle_pub_41[c].to_numpy(dtype=float)
            b = rec_mat[c].to_numpy(dtype=float)
            r = float(np.corrcoef(a, b)[0, 1])
            ma, mb = a.mean(), b.mean()
            va, vb = a.var(), b.var()
            cov = float(np.mean((a - ma) * (b - mb)))
            ccc_v = (2.0 * cov) / (va + vb + (ma - mb) ** 2 + 1e-9)
            mod_r.append(r)
            mod_ccc.append(float(ccc_v))
            mod_mae.append(float(np.mean(np.abs(a - b))))
        # 1,612-patient ranking preservation within the 41 CCLE panel
        s_pub = _score_matrix(atlas_norm, ccle_pub_41, "ccc")
        s_rec = _score_matrix(atlas_norm, rec_mat, "ccc")
        rank_ag = _ranking_agreement(s_pub, s_rec)
        # Also Pearson ranking preservation
        sp_pub = _score_matrix(atlas_norm, ccle_pub_41, "pearson")
        sp_rec = _score_matrix(atlas_norm, rec_mat, "pearson")
        rank_ag_p = _ranking_agreement(sp_pub, sp_rec)
        direct_rows.append({
            "Comparison": label,
            "Measured_TFs": len(meas),
            "PerModel_Pearson_Median": float(np.median(mod_r)),
            "PerModel_CCC_Median": float(np.median(mod_ccc)),
            "PerModel_Z_MAE_Median": float(np.median(mod_mae)),
            "Published_SD_Ratio": float(ccle_pub_41.std(axis=0, ddof=0).median() / patient_sd_med),
            "Reconstructed_SD_Ratio": float(rec_mat.std(axis=0, ddof=0).median() / patient_sd_med),
            "CCC_Rank_Spearman_Median": rank_ag["median_spearman_rho"],
            "CCC_Top1_Agree_Pct": 100.0 * rank_ag["top1_agreement"],
            "CCC_Top5_Jaccard": rank_ag["mean_top5_jaccard"],
            "Pearson_Rank_Spearman_Median": rank_ag_p["median_spearman_rho"],
            "Pearson_Top1_Agree_Pct": 100.0 * rank_ag_p["top1_agreement"],
        })
    direct_df = pd.DataFrame(direct_rows)
    direct_df.to_csv(OUT / "direct_published_vs_reconstructed_ccle.csv", index=False)

    # ------------------------------------------------------------------
    # 6. Check per-patient CCC vs Pearson margin when PDX/GBO beats CCLE
    # ------------------------------------------------------------------
    # For each patient, compare best CCLE vs best PDX vs best GBO under CCC and under Pearson
    best_ccc_ccle = ccc_119[ccle_cols].max(axis=1)
    best_ccc_pdx = ccc_119[pdx_cols].max(axis=1)
    best_ccc_gbo = ccc_119[gbo_cols].max(axis=1)
    best_rho_ccle = rho_119[ccle_cols].max(axis=1)
    best_rho_pdx = rho_119[pdx_cols].max(axis=1)
    best_rho_gbo = rho_119[gbo_cols].max(axis=1)

    # Also check: when a patient's Top-1 under CCC is PDX/GBO, how often does PDX/GBO also have higher Pearson rho than CCLE?
    top1_ccc_model = ccc_119.idxmax(axis=1)
    top1_ccc_type = unified_meta.loc[top1_ccc_model, "Model_Type"].values
    non_ccle_mask = top1_ccc_type != "Cell Line"
    non_ccle_top1_rho = np.array([rho_119.loc[pid, mid] for pid, mid in zip(atlas_norm.columns, top1_ccc_model)])
    ccle_beats_rho_when_losing_ccc = float(np.mean(best_rho_ccle.values[non_ccle_mask] > non_ccle_top1_rho[non_ccle_mask]))

    # Check within-panel drift axis distortion when culture_debiased is used in 119-model pool!
    # Wait: look at app.py line 434: drift_axis = ccle_data.mean(axis=1) - patient_data.mean(axis=1)
    drift_ccle_only = ccle_pub_z.mean(axis=1) - atlas_norm.mean(axis=1)
    drift_119_norm = float(np.linalg.norm(drift_119))
    drift_ccle_norm = float(np.linalg.norm(drift_ccle_only))
    drift_cosine = float(np.dot(drift_119, drift_ccle_only) / (drift_119_norm * drift_ccle_norm + 1e-12))

    summary = {
        "n_atlas_patients": int(atlas_norm.shape[1]),
        "unified_pool_counts": {"Cell Line": len(ccle_cols), "PDX": len(pdx_cols), "Organoid": len(gbo_cols), "Total": int(unified_z.shape[1])},
        "measured_tf_counts": {
            "CCLE_published": 539,
            "CCLE_reconstructed_min2": len(ccle_meas_tfs),
            "CCLE_reconstructed_min1": len(ccle_meas1_tfs),
            "Mayo_PDX_reconstructed_min2": len(mayo_meas_tfs),
            "GSE141945_GBO_reconstructed_min2": len(gbo_meas_tfs),
            "Common_PDX_and_GBO": len(common_pdx_gbo_tfs),
            "Common_All_Three_Reconstructed": len(common_measured_tfs),
        },
        "size_matched_11_11_11_top1_shares": sm_results,
        "when_non_ccle_wins_ccc_fraction_where_some_ccle_has_higher_pearson": ccle_beats_rho_when_losing_ccc,
        "patient_max_medians": {
            "CCC_CCLE": float(best_ccc_ccle.median()),
            "CCC_PDX": float(best_ccc_pdx.median()),
            "CCC_GBO": float(best_ccc_gbo.median()),
            "Rho_CCLE": float(best_rho_ccle.median()),
            "Rho_PDX": float(best_rho_pdx.median()),
            "Rho_GBO": float(best_rho_gbo.median()),
        },
        "drift_axis_119_vs_42_cosine": drift_cosine,
        "drift_axis_119_l2": drift_119_norm,
        "drift_axis_42_l2": drift_ccle_norm,
        "shipped_reconstruction_exact_match": {"mayo_max_abs_diff": mayo_max_diff, "gbo_max_abs_diff": gbo_max_diff},
    }
    (OUT / "unified_panel_audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("=== 1. PANEL DISTRIBUTION DIAGNOSTICS ===")
    print(panel_stats_df.round(4).to_string(index=False))
    print("\n=== 2. CROSS-PANEL SCORE DISTRIBUTIONS (1,612 PATIENTS) ===")
    print(dist_df.round(4).to_string(index=False))
    print("\n=== 3. UNIFIED 119-MODEL TOP-K DOMINANCE BY METRIC ===")
    print(metric_dom_df.round(3).to_string(index=False))
    print("\n=== 4. SIZE-MATCHED (11 CCLE + 11 PDX + 11 GBO) TOP-1 SHARES ===")
    print(json.dumps(sm_results, indent=2))
    print("\n=== 5. SENSITIVITY OF UNIFIED 119-MODEL CCC RANKINGS ===")
    print(sens_df[["Variant", "median_spearman_rho", "top1_agreement", "mean_top5_jaccard", "Top1_CCLE_Pct", "Top1_PDX_Pct", "Top1_GBO_Pct"]].round(4).to_string(index=False))
    print("\n=== 6. DIRECT PUBLISHED VS RECONSTRUCTED CCLE (41 LINES) ===")
    print(direct_df.round(4).to_string(index=False))
    print("\n=== 7. KEY MECHANISM CHECKS ===")
    print(f"When PDX/GBO wins CCC Top-1 ({100*non_ccle_mask.mean():.1f}% of patients), fraction where a CCLE line had strictly higher Pearson rho: {100*ccle_beats_rho_when_losing_ccc:.1f}%")
    print(f"Patient-max medians: CCC (CCLE={best_ccc_ccle.median():.3f}, PDX={best_ccc_pdx.median():.3f}, GBO={best_ccc_gbo.median():.3f}) | Pearson (CCLE={best_rho_ccle.median():.3f}, PDX={best_rho_pdx.median():.3f}, GBO={best_rho_gbo.median():.3f})")
    print(f"Drift axis 119-pool vs 42-CCLE: cosine={drift_cosine:.4f}, L2(119)={drift_119_norm:.3f} vs L2(42)={drift_ccle_norm:.3f}")


if __name__ == "__main__":
    main()
