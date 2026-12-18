"""Pre-Specified TCGA-GBM -> Mayo Clinic PDX Multi-Alteration Biological Concordance Benchmark.

Strictly executes the locked protocol saved in:
    scientific/reports/tcga_pdx_multialteration/protocol.json

No post-hoc metric selection, parameter tuning, or biomarker addition is permitted.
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

from scientific.reconstruction.identifiers import restore_R_names
from scientific.scripts.benchmark_cross_platform_baselines import _matrix_pearson
from scientific.scripts.benchmark_full_celligner import celligner_align
from scientific.scripts.run_presubmission_audit import _or_ci_woolf
from workflow_extensions import compute_extended_ras

OUT = ROOT / "scientific/reports/tcga_pdx_multialteration"
PROTOCOL_PATH = OUT / "protocol.json"


def parse_case_list(path: Path) -> set[str]:
    for line in path.read_text().splitlines():
        if line.startswith("case_list_ids:"):
            return {x.strip() for x in line.split(":", 1)[1].strip().split("\t") if x.strip()}
    raise ValueError(f"case_list_ids not found in {path}")


def bh_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    arr = np.asarray(pvals, dtype=float)
    order = np.argsort(arr)
    ranked = arr[order]
    adj = np.empty(m, dtype=float)
    running = 1.0
    for i in range(m - 1, -1, -1):
        running = min(running, ranked[i] * m / (i + 1))
        adj[i] = min(running, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = adj
    return out.tolist()


def build_alteration_vector(
    sample_ids: list[str],
    cna_df: pd.DataFrame,
    cna_callable_set: set[str],
    mut_ns_df: pd.DataFrame,
    wes_callable_set: set[str],
    gene: str,
    event_type: str,
) -> pd.Series:
    """Return Series indexed by sample_ids with values in {0.0, 1.0, np.nan}.

    Strictly excludes uncallable/missing measurements (np.nan); never imputes wild-type.
    """
    mut_pos = set(mut_ns_df.loc[mut_ns_df["Hugo_Symbol"] == gene, "Tumor_Sample_Barcode"])
    has_gene_cna = gene in cna_df.index
    cna_row = pd.to_numeric(cna_df.loc[gene], errors="coerce") if has_gene_cna else pd.Series(dtype=float)

    vals = {}
    for sid in sample_ids:
        cna_ok = (sid in cna_callable_set) and (sid in cna_row.index) and pd.notna(cna_row.loc[sid])
        wes_ok = sid in wes_callable_set
        if event_type == "amp":
            vals[sid] = float(cna_row.loc[sid] >= 2) if cna_ok else np.nan
        elif event_type == "homdel":
            vals[sid] = float(cna_row.loc[sid] <= -2) if cna_ok else np.nan
        elif event_type == "mut":
            vals[sid] = float(sid in mut_pos) if wes_ok else np.nan
        elif event_type == "homdel_or_mut":
            if cna_ok and wes_ok:
                vals[sid] = float((cna_row.loc[sid] <= -2) or (sid in mut_pos))
            else:
                vals[sid] = np.nan
        else:
            raise ValueError(f"Unknown event_type: {event_type}")
    return pd.Series(vals, index=sample_ids, dtype=float)


def weighted_balacc(y_true: np.ndarray, y_pred: np.ndarray, weights: np.ndarray) -> float:
    valid = np.isfinite(y_true) & np.isfinite(y_pred) & (weights > 0)
    if not np.any(valid):
        return np.nan
    yt = y_true[valid]
    yp = y_pred[valid]
    w = weights[valid]
    pos_w = w[yt == 1.0].sum()
    neg_w = w[yt == 0.0].sum()
    if pos_w <= 0 or neg_w <= 0:
        return np.nan
    tpr = w[(yt == 1.0) & (yp == 1.0)].sum() / pos_w
    tnr = w[(yt == 0.0) & (yp == 0.0)].sum() / neg_w
    return float(0.5 * (tpr + tnr))


def bootstrap_ci_and_p(samples: np.ndarray) -> dict:
    valid = samples[np.isfinite(samples)]
    n_valid = int(len(valid))
    lo, hi = np.percentile(valid, [2.5, 97.5]) if n_valid > 0 else (np.nan, np.nan)
    p_le = (1 + np.sum(valid <= 0.0)) / (n_valid + 1)
    p_ge = (1 + np.sum(valid >= 0.0)) / (n_valid + 1)
    p_two = float(min(1.0, 2.0 * min(p_le, p_ge))) if n_valid > 0 else np.nan
    return {
        "n_valid_draws": n_valid,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_two_sided": p_two,
        "boot_sd": float(np.std(valid, ddof=1)) if n_valid > 1 else np.nan,
    }


def main():
    protocol = json.loads(PROTOCOL_PATH.read_text())
    seed = int(protocol["seed"])
    B = int(protocol["bootstrap_replicates"])
    R_null = int(protocol["random_null_replicates"])
    nonsyn = set(protocol["nonsynonymous_classifications"])
    p_lo, p_hi = protocol["prevalence_bounds"]

    # 1. Load TCGA-GBM atlas links, influence, expression, and cBioPortal genomics
    links = pd.read_csv(ROOT / "scientific/reports/published_pipeline/gliovis/atlas_sample_links.csv")
    tcga_links = links[links["study"] == "TCGA_GBM"].copy().reset_index(drop=True)
    assert len(tcga_links) == protocol["tcga_expression_linked_unique_patients"]
    assert tcga_links["atlas_id"].nunique() == len(tcga_links)

    tcga_links["cbioportal_id"] = tcga_links["atlas_id"].astype(str) + "-01"
    atlas_ids = tcga_links["atlas_id"].astype(str).tolist()
    source_ids = tcga_links["source_sample_id"].astype(str).tolist()
    cbio_ids = tcga_links["cbioportal_id"].astype(str).tolist()

    tcga_dir = ROOT / "data/external/tcga_gbm_cbioportal" / protocol["tcga_source"]
    tcga_cna_cases = parse_case_list(tcga_dir / "case_lists/cases_cna.txt")
    tcga_wes_cases = parse_case_list(tcga_dir / "case_lists/cases_sequenced.txt")
    tcga_cna = (
        pd.read_csv(tcga_dir / "data_cna.txt", sep="\t")
        .dropna(subset=["Hugo_Symbol"])
        .drop_duplicates(subset=["Hugo_Symbol"], keep="first")
        .set_index("Hugo_Symbol")
    )
    tcga_mut = pd.read_csv(tcga_dir / "data_mutations.txt", sep="\t", comment="#", low_memory=False)
    tcga_mut_ns = tcga_mut[tcga_mut["Variant_Classification"].isin(nonsyn)].copy()

    # 2. Load frozen 66 Mayo Clinic PDXs (influence, RNA-seq expression, CNA, WES mutations)
    mayo_dir = ROOT / "data/external/mayo_pdx"
    ver_mat = pd.read_csv(ROOT / "data/verified_archetypes/verified_pdx_organoid_baselines.csv", index_col=0)
    ver_meta = pd.read_csv(ROOT / "data/verified_archetypes/verified_pdx_organoid_metadata.csv", index_col=0)
    mayo_pdxs = ver_meta.index[ver_meta["Model_Type"] == "PDX"].tolist()
    assert len(mayo_pdxs) == protocol["mayo_frozen_pool_size"]
    mayo_z_inf = ver_mat[mayo_pdxs].copy()

    rpkm = (
        pd.read_csv(mayo_dir / "data_mrna_seq_rpkm.txt", sep="\t")
        .dropna(subset=["Hugo_Symbol"])
        .drop_duplicates(subset=["Hugo_Symbol"], keep="first")
        .set_index("Hugo_Symbol")
    )
    rpkm = rpkm.apply(pd.to_numeric, errors="coerce").dropna()
    mayo_expr = np.log2(1.0 + np.clip(rpkm[mayo_pdxs], a_min=0.0, a_max=None))

    mayo_cna = (
        pd.read_csv(mayo_dir / "data_cna.txt", sep="\t")
        .dropna(subset=["Hugo_Symbol"])
        .drop_duplicates(subset=["Hugo_Symbol"], keep="first")
        .set_index("Hugo_Symbol")
    )
    mayo_mut = pd.read_csv(mayo_dir / "data_mutations.txt", sep="\t", low_memory=False)
    mayo_wes_cases = set(mayo_mut["Tumor_Sample_Barcode"].unique())
    mayo_mut_ns = mayo_mut[mayo_mut["Variant_Classification"].isin(nonsyn)].copy()
    mayo_cna_cases = set(mayo_cna.columns)

    # Verify protocol uncallable WES PDX list matches data exactly
    uncallable_wes = sorted(set(mayo_pdxs) - mayo_wes_cases)
    assert uncallable_wes == sorted(protocol["mayo_uncallable_wes_pdxs"]), f"Mismatch: {uncallable_wes}"

    # 3. Verify driver eligibility table strictly from genomic labels (before scoring)
    elig_rows = []
    tcga_labels = {}
    mayo_labels = {}
    for cand in protocol["canonical_candidates"]:
        cid, gene, etype = cand["id"], cand["gene"], cand["event_type"]
        t_vec = build_alteration_vector(cbio_ids, tcga_cna, tcga_cna_cases, tcga_mut_ns, tcga_wes_cases, gene, etype)
        t_vec.index = atlas_ids
        m_vec = build_alteration_vector(mayo_pdxs, mayo_cna, mayo_cna_cases, mayo_mut_ns, mayo_wes_cases, gene, etype)
        t_n = int(t_vec.notna().sum())
        t_pos = int((t_vec == 1.0).sum())
        m_n = int(m_vec.notna().sum())
        m_pos = int((m_vec == 1.0).sum())
        t_prev = t_pos / t_n
        m_prev = m_pos / m_n
        is_elig = (p_lo <= t_prev <= p_hi) and (p_lo <= m_prev <= p_hi)
        assert is_elig == bool(cand["eligible"]), f"Eligibility mismatch for {cid}"
        elig_rows.append({
            "Alteration": cid,
            "Gene": gene,
            "Event_Type": etype,
            "TCGA_Callable_N": t_n,
            "TCGA_Missing_Excluded_N": len(atlas_ids) - t_n,
            "TCGA_Pos_N": t_pos,
            "TCGA_Prevalence_Pct": 100.0 * t_prev,
            "Mayo_Callable_N": m_n,
            "Mayo_Missing_Excluded_N": len(mayo_pdxs) - m_n,
            "Mayo_Pos_N": m_pos,
            "Mayo_Prevalence_Pct": 100.0 * m_prev,
            "Eligible": is_elig,
            "Exclusion_Reason": "" if is_elig else cand.get("reason", ""),
        })
        if is_elig:
            tcga_labels[cid] = t_vec
            mayo_labels[cid] = m_vec

    elig_df = pd.DataFrame(elig_rows)
    elig_df.to_csv(OUT / "driver_eligibility_table.csv", index=False)
    eligible_ids = protocol["eligible_drivers"]
    assert set(tcga_labels.keys()) == set(eligible_ids)

    # Save exact patient-level ID mapping and assay coverage table
    cov_df = tcga_links[["atlas_id", "source_sample_id", "cbioportal_id"]].copy()
    cov_df["has_cna"] = cov_df["cbioportal_id"].isin(tcga_cna_cases) & cov_df["cbioportal_id"].isin(tcga_cna.columns)
    cov_df["has_wes"] = cov_df["cbioportal_id"].isin(tcga_wes_cases)
    cov_df["has_both_cna_wes"] = cov_df["has_cna"] & cov_df["has_wes"]
    for cid in eligible_ids:
        cov_df[cid] = tcga_labels[cid].values
    cov_df.to_csv(OUT / "tcga_sample_coverage_and_labels.csv", index=False)

    # 4. Load frozen TCGA-GBM influence and expression matrices and compute frozen recommendations
    atlas_norm = pd.read_csv(ROOT / "patient_influence_full_norm.csv", index_col=0)[atlas_ids]
    reg = pd.read_csv(ROOT / "scientific/reports/published_pipeline/R_name_registry.csv", keep_default_na=False)
    ex_raw = pd.read_csv(ROOT / "scientific/reports/published_pipeline/gliovis/TCGA_GBM_expression.csv.gz", index_col=0)
    ex_raw.columns = ex_raw.columns.astype(str)
    ex_restored, _ = restore_R_names(ex_raw, reg)
    tcga_ex = ex_restored[source_ids].copy()
    tcga_ex.columns = atlas_ids
    tcga_ex = tcga_ex.loc[np.isfinite(tcga_ex.to_numpy(dtype=float)).all(axis=1)]

    shared_genes = sorted(set(tcga_ex.index) & set(mayo_expr.index))
    assert len(shared_genes) == protocol["shared_finite_genes"], f"Shared genes={len(shared_genes)}"

    t_raw = tcga_ex.loc[shared_genes, atlas_ids].to_numpy(dtype=float)
    m_raw = mayo_expr.loc[shared_genes, mayo_pdxs].to_numpy(dtype=float)

    t_sd = t_raw.std(axis=1, ddof=0, keepdims=True)
    m_sd = m_raw.std(axis=1, ddof=0, keepdims=True)
    t_z = (t_raw - t_raw.mean(axis=1, keepdims=True)) / np.where(t_sd > 1e-12, t_sd, 1.0)
    m_z = (m_raw - m_raw.mean(axis=1, keepdims=True)) / np.where(m_sd > 1e-12, m_sd, 1.0)

    cp = protocol["celligner_params"]
    t_cel, m_cel, cel_diag = celligner_align(
        t_raw,
        m_raw,
        n_cpcs=cp["n_cpcs"],
        n_hvg=cp["n_hvg"],
        k_model=cp["k_model"],
        k_tumor=cp["k_tumor"],
        sigma=cp["sigma"],
        alpha=cp["alpha"],
    )
    print("Celligner MNN diagnostics:", cel_diag)

    score_mats = {
        "RegMatch Influence (CCC)": pd.DataFrame(
            {pid: compute_extended_ras(atlas_norm[pid], mayo_z_inf, method="ccc").values for pid in atlas_ids},
            index=mayo_pdxs,
        ).T,
        "Celligner (Raw -> cPCA+MNN, Pearson)": pd.DataFrame(
            _matrix_pearson(t_cel, m_cel), index=atlas_ids, columns=mayo_pdxs
        ),
        "Cohort-Z mRNA (Pearson)": pd.DataFrame(
            _matrix_pearson(t_z, m_z), index=atlas_ids, columns=mayo_pdxs
        ),
        "Raw mRNA (Pearson)": pd.DataFrame(
            _matrix_pearson(t_raw, m_raw), index=atlas_ids, columns=mayo_pdxs
        ),
    }

    pdx_to_idx = {p: i for i, p in enumerate(mayo_pdxs)}
    top1_by_method = {}
    top1_idx_by_method = {}
    div_rows = []
    uncallable_wes_set = set(uncallable_wes)

    for mname, smat in score_mats.items():
        top1 = smat.idxmax(axis=1)
        top1_by_method[mname] = top1
        top1_idx_by_method[mname] = np.array([pdx_to_idx[p] for p in top1], dtype=int)
        cnts = top1.value_counts()
        probs = cnts.values / cnts.sum()
        eff = float(np.exp(-np.sum(probs * np.log(probs + 1e-12))))
        n_unc_wes = int(top1.isin(uncallable_wes_set).sum())
        div_rows.append({
            "Method": mname,
            "N_Queries": len(top1),
            "Unique_PDXs_Selected": int(len(cnts)),
            "Pool_Size": len(mayo_pdxs),
            "Effective_PDXs_ExpH": eff,
            "Max_Hub_Pct": 100.0 * float(cnts.iloc[0] / len(top1)),
            "Max_Hub_PDX": str(cnts.index[0]),
            "Top5_PDXs_Share_Pct": 100.0 * float(cnts.iloc[:5].sum() / len(top1)),
            "Queries_To_8_Uncallable_WES_PDXs": n_unc_wes,
            "Queries_To_8_Uncallable_WES_Pct": 100.0 * n_unc_wes / len(top1),
        })
    div_df = pd.DataFrame(div_rows)
    div_df.to_csv(OUT / "recommendation_diversity_hubness.csv", index=False)

    # Save top-1 recommendations per patient for complete auditability
    rec_export = pd.DataFrame({"atlas_id": atlas_ids})
    for mname, s in top1_by_method.items():
        rec_export[mname] = s.values
    rec_export.to_csv(OUT / "patient_top1_recommendations.csv", index=False)

    # 5. Precompute per-method per-alteration y_true / y_pred arrays (shape: N_pat=518)
    N_pat = len(atlas_ids)
    N_pdx = len(mayo_pdxs)
    K = len(eligible_ids)

    y_true_mat = np.column_stack([tcga_labels[cid].to_numpy(dtype=float) for cid in eligible_ids])  # (518, 5)
    mayo_lbl_mat = np.column_stack([mayo_labels[cid].to_numpy(dtype=float) for cid in eligible_ids])  # (66, 5)

    y_pred_mats = {}
    for mname, pidx in top1_idx_by_method.items():
        y_pred_mats[mname] = mayo_lbl_mat[pidx, :]  # (518, 5), NaN where top-1 PDX uncallable

    # 6. Pre-generate shared bootstrap weight draws (identical across methods for exact paired contrasts!)
    rng = np.random.default_rng(seed)
    w_pat_draws = rng.multinomial(N_pat, np.full(N_pat, 1.0 / N_pat), size=B).astype(float)  # (B, 518)
    w_pdx_draws = rng.multinomial(N_pdx, np.full(N_pdx, 1.0 / N_pdx), size=B).astype(float)  # (B, 66)

    method_names = list(score_mats.keys())
    boot_bal = {m: {s: np.full((B, K), np.nan) for s in ("patient", "pdx", "twoway")} for m in method_names}
    point_bal = {m: np.full(K, np.nan) for m in method_names}

    ones_pat = np.ones(N_pat, dtype=float)
    for mname in method_names:
        yp_mat = y_pred_mats[mname]
        pidx = top1_idx_by_method[mname]
        for k in range(K):
            yt = y_true_mat[:, k]
            yp = yp_mat[:, k]
            point_bal[mname][k] = weighted_balacc(yt, yp, ones_pat)

        # Vectorized/fast bootstrap across B=5,000 draws
        for b in range(B):
            wp = w_pat_draws[b]
            wm = w_pdx_draws[b, pidx]
            w2 = wp * wm
            for k in range(K):
                yt = y_true_mat[:, k]
                yp = yp_mat[:, k]
                boot_bal[mname]["patient"][b, k] = weighted_balacc(yt, yp, wp)
                boot_bal[mname]["pdx"][b, k] = weighted_balacc(yt, yp, wm)
                boot_bal[mname]["twoway"][b, k] = weighted_balacc(yt, yp, w2)

    # 7. Exact Random-Recommendation Null Baseline (10,000 draws selecting uniformly among the 66 PDXs)
    rng_null = np.random.default_rng(seed + 1)
    null_bal = np.full((R_null, K), np.nan)
    for r in range(R_null):
        rand_pidx = rng_null.integers(0, N_pdx, size=N_pat)
        yp_rand = mayo_lbl_mat[rand_pidx, :]
        for k in range(K):
            null_bal[r, k] = weighted_balacc(y_true_mat[:, k], yp_rand[:, k], ones_pat)
    null_macro = np.nanmean(null_bal, axis=1)

    # 8. Compile per-alteration detailed table
    per_alt_rows = []
    for mname in method_names:
        yp_mat = y_pred_mats[mname]
        pvals_fish = []
        temp_rows = []
        for k, cid in enumerate(eligible_ids):
            yt = y_true_mat[:, k]
            yp = yp_mat[:, k]
            tcga_callable = np.isfinite(yt)
            pdx_callable = np.isfinite(yp)
            both_ok = tcga_callable & pdx_callable
            excl_pdx_unc = int((tcga_callable & ~pdx_callable).sum())
            yt_ok = yt[both_ok].astype(int)
            yp_ok = yp[both_ok].astype(int)

            a = int(((yt_ok == 1) & (yp_ok == 1)).sum())
            b = int(((yt_ok == 1) & (yp_ok == 0)).sum())
            c = int(((yt_ok == 0) & (yp_ok == 1)).sum())
            d = int(((yt_ok == 0) & (yp_ok == 0)).sum())
            or_val, or_lo, or_hi = _or_ci_woolf(a, b, c, d)
            _, p_fish = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
            pvals_fish.append(float(p_fish))

            tpr = a / (a + b) if (a + b) > 0 else np.nan
            fpr = c / (c + d) if (c + d) > 0 else np.nan
            tnr = d / (c + d) if (c + d) > 0 else np.nan
            bal = 0.5 * (tpr + tnr)

            ci_pat = bootstrap_ci_and_p(boot_bal[mname]["patient"][:, k])
            ci_pdx = bootstrap_ci_and_p(boot_bal[mname]["pdx"][:, k])
            ci_2w = bootstrap_ci_and_p(boot_bal[mname]["twoway"][:, k])

            temp_rows.append({
                "Method": mname,
                "Alteration": cid,
                "TCGA_Callable_N": int(tcga_callable.sum()),
                "Excluded_Uncallable_Top1_PDX_N": excl_pdx_unc,
                "Evaluated_N": int(both_ok.sum()),
                "TCGA_Pos_N": a + b,
                "TCGA_Neg_N": c + d,
                "TP_a": a,
                "FN_b": b,
                "FP_c": c,
                "TN_d": d,
                "Top1_Alt_in_Pos_Pct": 100.0 * tpr,
                "Top1_Alt_in_Neg_Pct": 100.0 * fpr,
                "Specificity_Pct": 100.0 * tnr,
                "BalAcc": bal,
                "BalAcc_Pat_95CI_Lo": ci_pat["ci_lo"],
                "BalAcc_Pat_95CI_Hi": ci_pat["ci_hi"],
                "BalAcc_PDX_95CI_Lo": ci_pdx["ci_lo"],
                "BalAcc_PDX_95CI_Hi": ci_pdx["ci_hi"],
                "BalAcc_TwoWay_95CI_Lo": ci_2w["ci_lo"],
                "BalAcc_TwoWay_95CI_Hi": ci_2w["ci_hi"],
                "OR": float(or_val),
                "OR_95CI_Lo": float(or_lo),
                "OR_95CI_Hi": float(or_hi),
                "Fisher_p": float(p_fish),
            })
        fdrs = bh_adjust(pvals_fish)
        for row, fdr in zip(temp_rows, fdrs):
            row["Fisher_BH_FDR"] = fdr
            per_alt_rows.append(row)

    per_alt_df = pd.DataFrame(per_alt_rows)
    per_alt_df.to_csv(OUT / "per_alteration_results.csv", index=False)

    # 9. Paired RegMatch vs. Celligner per-alteration contrasts (exact McNemar + 3 bootstrap CIs)
    reg_name = "RegMatch Influence (CCC)"
    cel_name = "Celligner (Raw -> cPCA+MNN, Pearson)"
    paired_rows = []
    for k, cid in enumerate(eligible_ids):
        yt = y_true_mat[:, k]
        yp_r = y_pred_mats[reg_name][:, k]
        yp_c = y_pred_mats[cel_name][:, k]
        joint_ok = np.isfinite(yt) & np.isfinite(yp_r) & np.isfinite(yp_c)
        ok_r = (yp_r[joint_ok] == yt[joint_ok])
        ok_c = (yp_c[joint_ok] == yt[joint_ok])
        n10 = int((ok_r & ~ok_c).sum())
        n01 = int((~ok_r & ok_c).sum())
        p_mcn = float(stats.binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0

        delta_pt = float(point_bal[reg_name][k] - point_bal[cel_name][k])
        d_pat = bootstrap_ci_and_p(boot_bal[reg_name]["patient"][:, k] - boot_bal[cel_name]["patient"][:, k])
        d_pdx = bootstrap_ci_and_p(boot_bal[reg_name]["pdx"][:, k] - boot_bal[cel_name]["pdx"][:, k])
        d_2w = bootstrap_ci_and_p(boot_bal[reg_name]["twoway"][:, k] - boot_bal[cel_name]["twoway"][:, k])
        paired_rows.append({
            "Alteration": cid,
            "Joint_Callable_N": int(joint_ok.sum()),
            "RegMatch_BalAcc": float(point_bal[reg_name][k]),
            "Celligner_BalAcc": float(point_bal[cel_name][k]),
            "Delta_BalAcc_Reg_minus_Cel": delta_pt,
            "Pat_95CI_Lo": d_pat["ci_lo"],
            "Pat_95CI_Hi": d_pat["ci_hi"],
            "Pat_Boot_p": d_pat["p_two_sided"],
            "PDX_95CI_Lo": d_pdx["ci_lo"],
            "PDX_95CI_Hi": d_pdx["ci_hi"],
            "PDX_Boot_p": d_pdx["p_two_sided"],
            "TwoWay_95CI_Lo": d_2w["ci_lo"],
            "TwoWay_95CI_Hi": d_2w["ci_hi"],
            "TwoWay_Boot_p": d_2w["p_two_sided"],
            "McNemar_n10": n10,
            "McNemar_n01": n01,
            "McNemar_p": p_mcn,
        })
    paired_df = pd.DataFrame(paired_rows)
    paired_df["McNemar_BH_FDR"] = bh_adjust(paired_df["McNemar_p"].tolist())
    paired_df["Pat_Boot_BH_FDR"] = bh_adjust(paired_df["Pat_Boot_p"].tolist())
    paired_df["PDX_Boot_BH_FDR"] = bh_adjust(paired_df["PDX_Boot_p"].tolist())
    paired_df.to_csv(OUT / "paired_regmatch_vs_celligner.csv", index=False)

    # 10. Primary Endpoint: Overall Macro-Average Balanced Accuracy across the K=5 eligible drivers
    macro_rows = []
    macro_boot = {}
    for mname in method_names:
        pt_macro = float(np.mean(point_bal[mname]))
        m_pat = np.mean(boot_bal[mname]["patient"], axis=1)
        m_pdx = np.mean(boot_bal[mname]["pdx"], axis=1)
        m_2w = np.mean(boot_bal[mname]["twoway"], axis=1)
        macro_boot[mname] = {"patient": m_pat, "pdx": m_pdx, "twoway": m_2w}

        ci_pat = bootstrap_ci_and_p(m_pat)
        ci_pdx = bootstrap_ci_and_p(m_pdx)
        ci_2w = bootstrap_ci_and_p(m_2w)
        p_gt_null_pat = bootstrap_ci_and_p(m_pat - 0.5)["p_two_sided"]
        p_gt_null_pdx = bootstrap_ci_and_p(m_pdx - 0.5)["p_two_sided"]
        p_gt_null_2w = bootstrap_ci_and_p(m_2w - 0.5)["p_two_sided"]

        n_fdr05 = int((per_alt_df[(per_alt_df["Method"] == mname) & (per_alt_df["Fisher_BH_FDR"] < 0.05) & (per_alt_df["OR"] > 1.0)]).shape[0])
        div_row = div_df[div_df["Method"] == mname].iloc[0]
        macro_rows.append({
            "Method": mname,
            "Macro_BalAcc": pt_macro,
            "Pat_95CI_Lo": ci_pat["ci_lo"],
            "Pat_95CI_Hi": ci_pat["ci_hi"],
            "PDX_95CI_Lo": ci_pdx["ci_lo"],
            "PDX_95CI_Hi": ci_pdx["ci_hi"],
            "TwoWay_95CI_Lo": ci_2w["ci_lo"],
            "TwoWay_95CI_Hi": ci_2w["ci_hi"],
            "Valid_PDX_Boot_Draws": ci_pdx["n_valid_draws"],
            "p_vs_0.5_Pat": p_gt_null_pat,
            "p_vs_0.5_PDX": p_gt_null_pdx,
            "p_vs_0.5_TwoWay": p_gt_null_2w,
            "Drivers_Positive_FDR05": f"{n_fdr05}/{K}",
            "Unique_PDXs": int(div_row["Unique_PDXs_Selected"]),
            "Eff_PDXs": float(div_row["Effective_PDXs_ExpH"]),
            "Max_Hub_Pct": float(div_row["Max_Hub_Pct"]),
        })

    # Add Random Baseline row
    null_lo, null_hi = np.percentile(null_macro, [2.5, 97.5])
    macro_rows.append({
        "Method": "Random Baseline (Uniform 66 PDXs)",
        "Macro_BalAcc": 0.500,
        "Pat_95CI_Lo": float(null_lo),
        "Pat_95CI_Hi": float(null_hi),
        "PDX_95CI_Lo": np.nan,
        "PDX_95CI_Hi": np.nan,
        "TwoWay_95CI_Lo": np.nan,
        "TwoWay_95CI_Hi": np.nan,
        "Valid_PDX_Boot_Draws": R_null,
        "p_vs_0.5_Pat": 1.0,
        "p_vs_0.5_PDX": 1.0,
        "p_vs_0.5_TwoWay": 1.0,
        "Drivers_Positive_FDR05": "0/5",
        "Unique_PDXs": 66,
        "Eff_PDXs": 66.0,
        "Max_Hub_Pct": 100.0 / 66.0,
    })

    macro_df = pd.DataFrame(macro_rows)
    macro_df.to_csv(OUT / "overall_macro_comparison.csv", index=False)

    # Primary head-to-head contrast: RegMatch CCC - Celligner
    primary_contrast = {
        "delta_macro_balacc_reg_minus_cel": float(np.mean(point_bal[reg_name]) - np.mean(point_bal[cel_name])),
        "patient_bootstrap": bootstrap_ci_and_p(macro_boot[reg_name]["patient"] - macro_boot[cel_name]["patient"]),
        "pdx_cluster_bootstrap": bootstrap_ci_and_p(macro_boot[reg_name]["pdx"] - macro_boot[cel_name]["pdx"]),
        "twoway_cluster_bootstrap": bootstrap_ci_and_p(macro_boot[reg_name]["twoway"] - macro_boot[cel_name]["twoway"]),
        "celligner_mnn_diagnostics": cel_diag,
    }
    (OUT / "primary_contrast_summary.json").write_text(json.dumps(primary_contrast, indent=2))

    # Print crisp console summary
    print("\n=== PRIMARY ENDPOINT: MACRO-AVERAGE BALANCED ACCURACY (K=5 ELIGIBLE DRIVERS) ===")
    print(macro_df[["Method", "Macro_BalAcc", "Pat_95CI_Lo", "Pat_95CI_Hi", "PDX_95CI_Lo", "PDX_95CI_Hi", "TwoWay_95CI_Lo", "TwoWay_95CI_Hi", "Drivers_Positive_FDR05", "Eff_PDXs", "Max_Hub_Pct"]].round(4).to_string(index=False))

    print("\n=== PRIMARY HEAD-TO-HEAD CONTRAST: RegMatch CCC - Celligner ===")
    print(json.dumps(primary_contrast, indent=2))

    print("\n=== PER-ALTERATION RESULTS (ALL 5 ELIGIBLE DRIVERS) ===")
    print(per_alt_df[["Method", "Alteration", "Evaluated_N", "Excluded_Uncallable_Top1_PDX_N", "Top1_Alt_in_Pos_Pct", "Top1_Alt_in_Neg_Pct", "BalAcc", "BalAcc_Pat_95CI_Lo", "BalAcc_Pat_95CI_Hi", "BalAcc_PDX_95CI_Lo", "BalAcc_PDX_95CI_Hi", "OR", "Fisher_p", "Fisher_BH_FDR"]].round(4).to_string(index=False))

    print("\n=== PAIRED REGMATCH VS CELLIGNER PER ALTERATION ===")
    print(paired_df[["Alteration", "Joint_Callable_N", "RegMatch_BalAcc", "Celligner_BalAcc", "Delta_BalAcc_Reg_minus_Cel", "Pat_95CI_Lo", "Pat_95CI_Hi", "PDX_95CI_Lo", "PDX_95CI_Hi", "McNemar_n10", "McNemar_n01", "McNemar_p", "McNemar_BH_FDR"]].round(4).to_string(index=False))

    print("\n=== RECOMMENDATION DIVERSITY & HUBNESS (N=518 TCGA-GBM QUERIES) ===")
    print(div_df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
