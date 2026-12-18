"""Pre-Specified Mayo Clinic PDX In Vivo Growth-Kinetics Validation of RegMatch Cell-Cycle Explanations.

Strictly executes the locked protocol saved in:
    scientific/reports/mayo_pdx_growth_kinetics/protocol.json

Primary analysis: 62 independent phenotyped Mayo Clinic RNA-seq PDXs (zero query pseudoreplication).
Practical demonstration: TCGA-GBM (N=518) near-tie candidate pools with strictly PDX-level inference
(62-PDX cluster bootstrap + 10,000 Monte Carlo PDX-label permutations + unique-PDX-pair deduplication).
"""
from __future__ import annotations

import json
import re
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
from workflow_extensions import compute_extended_ras

OUT = ROOT / "scientific/reports/mayo_pdx_growth_kinetics"
PROTOCOL_PATH = OUT / "protocol.json"


def spearman_vec(x: np.ndarray, y: np.ndarray) -> float:
    return float(stats.spearmanr(x, y).statistic)


def mc_perm_spearman(x: np.ndarray, y: np.ndarray, R: int, rng: np.random.Generator) -> dict:
    obs = spearman_vec(x, y)
    rx = stats.rankdata(x)
    rx = rx - rx.mean()
    rx_norm = np.linalg.norm(rx)
    ry = stats.rankdata(y)
    ry_c = ry - ry.mean()
    ry_norm = np.linalg.norm(ry_c)
    # Vectorized Monte Carlo permutations of y ranks
    n = len(y)
    null_rhos = np.empty(R, dtype=float)
    for r in range(R):
        perm = rng.permutation(ry_c)
        null_rhos[r] = float(np.dot(rx, perm) / (rx_norm * ry_norm))
    p_one = float((1 + np.sum(null_rhos <= obs)) / (R + 1))
    p_two = float((1 + np.sum(np.abs(null_rhos) >= abs(obs))) / (R + 1))
    return {"rho": obs, "p_mc_one_sided_less": p_one, "p_mc_two_sided": p_two}


def bootstrap_spearman_and_contrasts(
    predictors: dict[str, np.ndarray],
    y: np.ndarray,
    B: int,
    rng: np.random.Generator,
    primary_key: str,
) -> tuple[dict, dict]:
    n = len(y)
    idx_draws = rng.integers(0, n, size=(B, n))
    boot_rhos = {k: np.full(B, np.nan) for k in predictors}
    for b in range(B):
        idx = idx_draws[b]
        yb = y[idx]
        if np.std(yb) == 0:
            continue
        for k, x in predictors.items():
            xb = x[idx]
            if np.std(xb) == 0:
                continue
            boot_rhos[k][b] = spearman_vec(xb, yb)

    ci_out = {}
    for k, arr in boot_rhos.items():
        v = arr[np.isfinite(arr)]
        lo, hi = np.percentile(v, [2.5, 97.5])
        ci_out[k] = {"ci_lo": float(lo), "ci_hi": float(hi), "boot_sd": float(np.std(v, ddof=1)), "n_valid": int(len(v))}

    contrasts = {}
    obs_prim = spearman_vec(predictors[primary_key], y)
    for k in predictors:
        if k == primary_key:
            continue
        obs_ctrl = spearman_vec(predictors[k], y)
        diff = boot_rhos[primary_key] - boot_rhos[k]
        v = diff[np.isfinite(diff)]
        lo, hi = np.percentile(v, [2.5, 97.5])
        p_le = (1 + np.sum(v <= 0.0)) / (len(v) + 1)
        p_ge = (1 + np.sum(v >= 0.0)) / (len(v) + 1)
        contrasts[k] = {
            "delta_rho_reg_minus_ctrl": float(obs_prim - obs_ctrl),
            "ci_lo": float(lo),
            "ci_hi": float(hi),
            "p_two_sided_boot": float(min(1.0, 2.0 * min(p_le, p_ge))),
            "n_valid": int(len(v)),
        }
    return ci_out, contrasts


def evaluate_neartie_queries(
    score_mat: pd.DataFrame,
    pdx_62: list[str],
    pdx_predictor: pd.Series,
    pdx_outcome: pd.Series,
    regmatch_cc_inf: pd.Series,
    window: float,
    min_gap_sd: float,
    w_pdx_draws: np.ndarray,
    perm_y_draws: np.ndarray,
    pdx_to_idx: dict[str, int],
) -> dict:
    """Evaluate near-tie candidate pools with strictly PDX-level uncertainty (zero query pseudoreplication).

    Eligibility of near-tie queries is defined identically by global score window (|score - top1| <= window)
    over callable phenotyped PDXs and RegMatch cell-cycle spread >= min_gap_sd, so expression controls are
    tested on the exact same qualifying near-tie candidate pools.
    """
    sub_scores = score_mat[pdx_62]
    hi_idx_list, lo_idx_list = [], []
    uniq_pairs = {}
    n_neartie_total = 0

    for pid in sub_scores.index:
        row = sub_scores.loc[pid]
        cands = row[row >= row.max() - window].index.tolist()
        if len(cands) < 2:
            continue
        n_neartie_total += 1
        # Check whether the near-tie pool has >= min_gap_sd spread in RegMatch cell-cycle influence
        rm_vals = regmatch_cc_inf.loc[cands]
        if float(rm_vals.max() - rm_vals.min()) < min_gap_sd:
            continue
        # Rank candidates in this identical near-tie pool by the tested predictor (RegMatch CC / 7-TF mRNA / MKI67)
        pred_vals = pdx_predictor.loc[cands]
        hi_pdx = str(pred_vals.idxmax())
        lo_pdx = str(pred_vals.idxmin())
        if hi_pdx == lo_pdx:
            continue
        hi_idx_list.append(pdx_to_idx[hi_pdx])
        lo_idx_list.append(pdx_to_idx[lo_pdx])
        pair_key = (hi_pdx, lo_pdx)
        uniq_pairs[pair_key] = uniq_pairs.get(pair_key, 0) + 1

    hi_idx = np.asarray(hi_idx_list, dtype=int)
    lo_idx = np.asarray(lo_idx_list, dtype=int)
    y_vec = pdx_outcome.loc[pdx_62].to_numpy(dtype=float)
    diffs = y_vec[hi_idx] - y_vec[lo_idx]  # negative = high-CC candidate reaches moribund faster

    # Deduplicated unique-ordered-pair metric (and unique-unordered-pair metric)
    uniq_pair_keys = list(uniq_pairs.keys())
    u_hi = np.array([pdx_to_idx[a] for a, _ in uniq_pair_keys], dtype=int)
    u_lo = np.array([pdx_to_idx[b] for _, b in uniq_pair_keys], dtype=int)
    u_diffs = y_vec[u_hi] - y_vec[u_lo]

    obs_q_mean = float(np.mean(diffs))
    obs_u_mean = float(np.mean(u_diffs))
    obs_frac_faster = float(np.mean(diffs < 0))
    obs_u_frac_faster = float(np.mean(u_diffs < 0))

    # 62-PDX cluster bootstrap (weight each query/pair by w[hi] * w[lo] or (w[hi]+w[lo])/2;
    # use product w[hi]*w[lo] so a pair is included only when BOTH constituent PDXs are resampled,
    # faithfully reflecting finite-PDX-panel pair sampling variance!)
    B = w_pdx_draws.shape[0]
    boot_q = np.full(B, np.nan)
    boot_u = np.full(B, np.nan)
    for b in range(B):
        w = w_pdx_draws[b]
        wq = w[hi_idx] * w[lo_idx]
        if wq.sum() > 0:
            boot_q[b] = float(np.sum(wq * diffs) / np.sum(wq))
        wu = w[u_hi] * w[u_lo]
        if wu.sum() > 0:
            boot_u[b] = float(np.sum(wu * u_diffs) / np.sum(wu))

    # 10,000 Monte Carlo permutations of the 62 PDX phenotype labels (zero query pseudoreplication!)
    R = perm_y_draws.shape[0]
    null_q = np.empty(R, dtype=float)
    null_u = np.empty(R, dtype=float)
    for r in range(R):
        yp = perm_y_draws[r]
        null_q[r] = float(np.mean(yp[hi_idx] - yp[lo_idx]))
        null_u[r] = float(np.mean(yp[u_hi] - yp[u_lo]))

    bq_v = boot_q[np.isfinite(boot_q)]
    bu_v = boot_u[np.isfinite(boot_u)]
    return {
        "N_NearTie_Queries_Total": int(n_neartie_total),
        "N_Qualifying_Queries": int(len(diffs)),
        "N_Unique_Directed_Pairs": int(len(u_diffs)),
        "N_Unique_High_PDXs": int(len(set(hi_idx.tolist()))),
        "N_Unique_Low_PDXs": int(len(set(lo_idx.tolist()))),
        "Query_Mean_Diff_Days": obs_q_mean,
        "Query_Median_Diff_Days": float(np.median(diffs)),
        "Query_Frac_Faster_Pct": 100.0 * obs_frac_faster,
        "Query_PDXBoot_95CI_Lo": float(np.percentile(bq_v, 2.5)),
        "Query_PDXBoot_95CI_Hi": float(np.percentile(bq_v, 97.5)),
        "Query_MCPerm_p_one_sided": float((1 + np.sum(null_q <= obs_q_mean)) / (R + 1)),
        "Query_MCPerm_p_two_sided": float((1 + np.sum(np.abs(null_q) >= abs(obs_q_mean))) / (R + 1)),
        "UniquePair_Mean_Diff_Days": obs_u_mean,
        "UniquePair_Median_Diff_Days": float(np.median(u_diffs)),
        "UniquePair_Frac_Faster_Pct": 100.0 * obs_u_frac_faster,
        "UniquePair_PDXBoot_95CI_Lo": float(np.percentile(bu_v, 2.5)),
        "UniquePair_PDXBoot_95CI_Hi": float(np.percentile(bu_v, 97.5)),
        "UniquePair_MCPerm_p_one_sided": float((1 + np.sum(null_u <= obs_u_mean)) / (R + 1)),
        "UniquePair_MCPerm_p_two_sided": float((1 + np.sum(np.abs(null_u) >= abs(obs_u_mean))) / (R + 1)),
    }


def main():
    protocol = json.loads(PROTOCOL_PATH.read_text())
    seed = int(protocol["seed"])
    B = int(protocol["bootstrap_replicates"])
    R = int(protocol["mc_permutations"])
    cc_tfs = protocol["cell_cycle_program_tfs"]
    win = float(protocol["near_tie_window_ccc"])
    min_gap = float(protocol["near_tie_min_cc_gap_sd"])

    # 1. Load frozen 66 Mayo Clinic PDXs & Table S3B growth phenotypes
    ver_mat = pd.read_csv(ROOT / "data/verified_archetypes/verified_pdx_organoid_baselines.csv", index_col=0)
    ver_meta = pd.read_csv(ROOT / "data/verified_archetypes/verified_pdx_organoid_metadata.csv", index_col=0)
    mayo_66 = sorted(ver_meta.index[ver_meta["Model_Type"] == "PDX"].tolist())
    assert len(mayo_66) == protocol["pdx_pool_size"]
    mayo_inf = ver_mat[mayo_66].copy()

    rpkm = (
        pd.read_csv(ROOT / "data/external/mayo_pdx/data_mrna_seq_rpkm.txt", sep="\t")
        .dropna(subset=["Hugo_Symbol"])
        .drop_duplicates(subset=["Hugo_Symbol"], keep="first")
        .set_index("Hugo_Symbol")
    )
    rpkm = rpkm.apply(pd.to_numeric, errors="coerce").dropna()
    mayo_expr = np.log2(1.0 + np.clip(rpkm[mayo_66], a_min=0.0, a_max=None))
    # Per-gene Z-score across the frozen 66 Mayo PDXs
    m_sd = mayo_expr.std(axis=1, ddof=0).replace(0.0, np.nan)
    mayo_expr_z = mayo_expr.sub(mayo_expr.mean(axis=1), axis=0).div(m_sd, axis=0).fillna(0.0)

    # Parse Vaubel et al. 2020 Table S3B
    s3b = pd.read_excel(
        ROOT / "data/external/mayo_pdx/vaubel2020_supplements/NIHMS1546970-supplement-4.xlsx",
        sheet_name="Table S3B",
        header=1,
    )
    suf_map = {p.replace("Mayo-PDX-Sarkaria-", "").upper(): p for p in mayo_66}

    def match_pdx(raw_val):
        if pd.isna(raw_val):
            return None
        s = re.sub(r"\.0$", "", re.sub(r"^GBM[-_ ]?", "", str(raw_val).strip().upper()))
        return suf_map.get(s)

    s3b["PDX_ID"] = s3b[s3b.columns[0]].apply(match_pdx)
    s3b_ov = s3b[s3b["PDX_ID"].notna()].drop_duplicates(subset=["PDX_ID"]).set_index("PDX_ID")
    ortho = pd.to_numeric(s3b_ov["Days to Moribund Orthotopic"], errors="coerce").reindex(mayo_66)
    flank = pd.to_numeric(s3b_ov["Days in Flank"], errors="coerce").reindex(mayo_66)

    pdx_62 = sorted(ortho.dropna().index.tolist())
    assert len(pdx_62) == protocol["phenotyped_pdx_count"]
    assert sorted(flank.dropna().index.tolist()) == pdx_62
    assert sorted(set(mayo_66) - set(pdx_62)) == sorted(protocol["excluded_missing_pdxs"])

    # 2. Construct frozen predictors across all 66 Mayo PDXs (and slice to the 62 phenotyped PDXs)
    pred_regmatch = mayo_inf.loc[cc_tfs].mean(axis=0)
    pred_7tf_mrna = mayo_expr_z.loc[cc_tfs].mean(axis=0)
    pred_mki67 = mayo_expr_z.loc["MKI67"]

    # Export clean 62-PDX analytical table
    pdx_tbl = pd.DataFrame({
        "PDX_ID": pdx_62,
        "Days_to_Moribund_Orthotopic": ortho.loc[pdx_62].values,
        "Days_in_Flank": flank.loc[pdx_62].values,
        "RegMatch_CellCycle_Influence": pred_regmatch.loc[pdx_62].values,
        "Control_7TF_mRNA_Z": pred_7tf_mrna.loc[pdx_62].values,
        "Control_MKI67_mRNA_Z": pred_mki67.loc[pdx_62].values,
    })
    pdx_tbl.to_csv(OUT / "mayo_62_pdx_growth_dataset.csv", index=False)

    # 3. PRIMARY ANALYSIS: 62 independent phenotyped Mayo PDXs (zero query pseudoreplication)
    predictors_62 = {
        "RegMatch Cell-Cycle Influence (7 TFs)": pred_regmatch.loc[pdx_62].to_numpy(dtype=float),
        "7-TF Cell-Cycle mRNA (mean Z)": pred_7tf_mrna.loc[pdx_62].to_numpy(dtype=float),
        "MKI67 mRNA (Z)": pred_mki67.loc[pdx_62].to_numpy(dtype=float),
    }
    prim_key = "RegMatch Cell-Cycle Influence (7 TFs)"

    rng = np.random.default_rng(seed)
    primary_rows = []
    contrast_records = {}
    quartile_rows = []

    for out_label, y_series in [
        ("Days to Moribund Orthotopic [Primary]", ortho.loc[pdx_62]),
        ("Days in Flank [Secondary]", flank.loc[pdx_62]),
    ]:
        y = y_series.to_numpy(dtype=float)
        log_y = np.log2(y)
        ci_map, contrasts = bootstrap_spearman_and_contrasts(predictors_62, y, B, rng, prim_key)
        contrast_records[out_label] = contrasts

        for pname, x in predictors_62.items():
            mc = mc_perm_spearman(x, y, R, rng)
            r_log, p_log = stats.pearsonr(x, log_y)
            primary_rows.append({
                "Outcome": out_label,
                "Predictor": pname,
                "N_Independent_PDXs": len(y),
                "Spearman_rho": mc["rho"],
                "PDX_Boot_95CI_Lo": ci_map[pname]["ci_lo"],
                "PDX_Boot_95CI_Hi": ci_map[pname]["ci_hi"],
                "MC_Perm_p_one_sided_less": mc["p_mc_one_sided_less"],
                "MC_Perm_p_two_sided": mc["p_mc_two_sided"],
                "Pearson_r_log2Days": float(r_log),
                "Pearson_p_log2Days": float(p_log),
            })

            # Top vs Bottom quartile (N=16 vs N=16)
            order = np.argsort(x)
            bot16 = y[order[:16]]
            top16 = y[order[-16:]]
            u_stat, u_p = stats.mannwhitneyu(top16, bot16, alternative="two-sided")
            quartile_rows.append({
                "Outcome": out_label,
                "Predictor": pname,
                "TopQ_N": 16,
                "TopQ_Median_Days": float(np.median(top16)),
                "TopQ_IQR_Days": f"[{np.percentile(top16, 25):.1f}, {np.percentile(top16, 75):.1f}]",
                "BotQ_N": 16,
                "BotQ_Median_Days": float(np.median(bot16)),
                "BotQ_IQR_Days": f"[{np.percentile(bot16, 25):.1f}, {np.percentile(bot16, 75):.1f}]",
                "Delta_Median_Top_minus_Bot": float(np.median(top16) - np.median(bot16)),
                "MannWhitney_p_two_sided": float(u_p),
            })

    prim_df = pd.DataFrame(primary_rows)
    prim_df.to_csv(OUT / "primary_62_pdx_associations.csv", index=False)
    quart_df = pd.DataFrame(quartile_rows)
    quart_df.to_csv(OUT / "quartile_62_pdx_summary.csv", index=False)
    (OUT / "paired_predictor_contrasts.json").write_text(json.dumps(contrast_records, indent=2))

    # Also check correlation between Orthotopic and Flank growth themselves + between predictors (diagnostic)
    diag = {
        "ortho_vs_flank_spearman": spearman_vec(ortho.loc[pdx_62].to_numpy(), flank.loc[pdx_62].to_numpy()),
        "regmatch_cc_vs_7tf_mrna_spearman": spearman_vec(predictors_62[prim_key], predictors_62["7-TF Cell-Cycle mRNA (mean Z)"]),
        "regmatch_cc_vs_mki67_spearman": spearman_vec(predictors_62[prim_key], predictors_62["MKI67 mRNA (Z)"]),
        "7tf_mrna_vs_mki67_spearman": spearman_vec(predictors_62["7-TF Cell-Cycle mRNA (mean Z)"], predictors_62["MKI67 mRNA (Z)"]),
    }

    # 4. PRACTICAL DEMONSTRATION: Near-Tie Patient-Query Analysis (518 TCGA-GBM x 66 Mayo PDXs, PDX-level inference)
    links = pd.read_csv(ROOT / "scientific/reports/published_pipeline/gliovis/atlas_sample_links.csv")
    tcga_links = links[links["study"] == "TCGA_GBM"].copy().reset_index(drop=True)
    atlas_ids = tcga_links["atlas_id"].astype(str).tolist()
    source_ids = tcga_links["source_sample_id"].astype(str).tolist()

    atlas_norm = pd.read_csv(ROOT / "patient_influence_full_norm.csv", index_col=0)[atlas_ids]
    s_reg = pd.DataFrame(
        {pid: compute_extended_ras(atlas_norm[pid], mayo_inf, method="ccc").values for pid in atlas_ids},
        index=mayo_66,
    ).T

    # Frozen Celligner recommendations on the exact same 518 TCGA-GBM x 66 Mayo PDXs
    reg = pd.read_csv(ROOT / "scientific/reports/published_pipeline/R_name_registry.csv", keep_default_na=False)
    ex_raw = pd.read_csv(ROOT / "scientific/reports/published_pipeline/gliovis/TCGA_GBM_expression.csv.gz", index_col=0)
    ex_raw.columns = ex_raw.columns.astype(str)
    ex_restored, _ = restore_R_names(ex_raw, reg)
    tcga_ex = ex_restored[source_ids].copy()
    tcga_ex.columns = atlas_ids
    tcga_ex = tcga_ex.loc[np.isfinite(tcga_ex.to_numpy(dtype=float)).all(axis=1)]
    shared_genes = sorted(set(tcga_ex.index) & set(mayo_expr.index))
    t_raw = tcga_ex.loc[shared_genes, atlas_ids].to_numpy(dtype=float)
    m_raw = mayo_expr.loc[shared_genes, mayo_66].to_numpy(dtype=float)
    cp = protocol["celligner_params"]
    t_cel, m_cel, _ = celligner_align(
        t_raw, m_raw,
        n_cpcs=cp["n_cpcs"], n_hvg=cp["n_hvg"],
        k_model=cp["k_model"], k_tumor=cp["k_tumor"],
        sigma=cp["sigma"], alpha=cp["alpha"],
    )
    s_cel = pd.DataFrame(_matrix_pearson(t_cel, m_cel), index=atlas_ids, columns=mayo_66)

    # Pre-generate shared 62-PDX cluster bootstrap weights and 10,000 Monte Carlo PDX-label permutations
    pdx_to_idx = {p: i for i, p in enumerate(pdx_62)}
    N62 = len(pdx_62)
    w_pdx_draws = rng.multinomial(N62, np.full(N62, 1.0 / N62), size=B).astype(float)

    nt_rows = []
    for out_label, y_series in [
        ("Days to Moribund Orthotopic [Primary]", ortho),
        ("Days in Flank [Secondary]", flank),
    ]:
        y62 = y_series.loc[pdx_62].to_numpy(dtype=float)
        perm_y_draws = np.array([rng.permutation(y62) for _ in range(R)])

        for pool_label, smat in [
            ("RegMatch CCC Near-Ties (|CCC-top1|<=0.03)", s_reg),
            ("Celligner Near-Ties (|r-top1|<=0.03)", s_cel),
        ]:
            for pred_label, p_ser in [
                ("RegMatch Cell-Cycle Influence (7 TFs)", pred_regmatch),
                ("7-TF Cell-Cycle mRNA (mean Z)", pred_7tf_mrna),
                ("MKI67 mRNA (Z)", pred_mki67),
            ]:
                res = evaluate_neartie_queries(
                    score_mat=smat,
                    pdx_62=pdx_62,
                    pdx_predictor=p_ser,
                    pdx_outcome=y_series,
                    regmatch_cc_inf=pred_regmatch,
                    window=win,
                    min_gap_sd=min_gap,
                    w_pdx_draws=w_pdx_draws,
                    perm_y_draws=perm_y_draws,
                    pdx_to_idx=pdx_to_idx,
                )
                nt_rows.append({"Outcome": out_label, "NearTie_Pool": pool_label, "TieBreak_Criterion": pred_label, **res})

    nt_df = pd.DataFrame(nt_rows)
    nt_df.to_csv(OUT / "neartie_practical_demonstration.csv", index=False)

    # Per-TF individual diagnostic (reported transparently, NOT used to tune!)
    tf_rows = []
    for tf in cc_tfs:
        for out_label, y_series in [("Orthotopic", ortho.loc[pdx_62]), ("Flank", flank.loc[pdx_62])]:
            y = y_series.to_numpy(dtype=float)
            rho_inf = spearman_vec(mayo_inf.loc[tf, pdx_62].to_numpy(dtype=float), y)
            rho_mrna = spearman_vec(mayo_expr_z.loc[tf, pdx_62].to_numpy(dtype=float), y)
            tf_rows.append({"Outcome": out_label, "TF": tf, "Influence_rho": rho_inf, "mRNA_rho": rho_mrna})
    tf_df = pd.DataFrame(tf_rows)
    tf_df.to_csv(OUT / "per_tf_diagnostic.csv", index=False)

    summary = {"diagnostics": diag, "paired_contrasts": contrast_records}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    # Print full results cleanly
    print("=== DIAGNOSTIC CORRELATIONS (N=62 INDEPENDENT MAYO PDXs) ===")
    print(json.dumps(diag, indent=2))

    print("\n=== PRIMARY ANALYSIS: 62 INDEPENDENT MAYO PDXs (SPEARMAN RHO & 10,000 MONTE CARLO PERMUTATIONS) ===")
    print(prim_df.round(4).to_string(index=False))

    print("\n=== PAIRED PREDICTOR CONTRASTS ON 62 PDXs (DELTA RHO = REGMATCH - CONTROL; NEGATIVE = STRONGER INVERSE) ===")
    print(json.dumps(contrast_records, indent=2))

    print("\n=== TOP VS BOTTOM QUARTILE (N=16 vs N=16 PDXs) ===")
    print(quart_df.round(3).to_string(index=False))

    print("\n=== PRACTICAL DEMONSTRATION: NEAR-TIE CANDIDATE SEPARATION (PDX-LEVEL UNCERTAINTY ONLY) ===")
    cols = [
        "Outcome", "NearTie_Pool", "TieBreak_Criterion",
        "N_Qualifying_Queries", "N_Unique_Directed_Pairs",
        "UniquePair_Mean_Diff_Days", "UniquePair_PDXBoot_95CI_Lo", "UniquePair_PDXBoot_95CI_Hi",
        "UniquePair_MCPerm_p_two_sided", "Query_Mean_Diff_Days", "Query_MCPerm_p_two_sided",
    ]
    print(nt_df[cols].round(3).to_string(index=False))

    print("\n=== PER-TF DIAGNOSTIC (NOT USED FOR TUNING) ===")
    print(tf_df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
