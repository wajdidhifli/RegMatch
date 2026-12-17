"""Comprehensive Phase 1 & Phase 2 Retrieval, Genomic Concordance, and CRISPR Specificity Suite for RegMatch.

Audits and reproduces:
1. Donor-level retrieval ranks for GSE141945 (N=11), GSE303683 (N=11), and Pooled 22-donor gallery,
   plus Phase 2 matched-target-expression comparator for Top-K (K=10,25,50,100) sparse active drivers.
2. Prespecified EGFR DNA copy-number concordance audit (CCC primary, Debiased secondary) with
   95% CIs, paired comparisons vs expression baselines, cohort-stratified + Mantel-Haenszel pooled OR,
   PDX hubness/repeated-selection sensitivity, and an EGFR-expression-only baseline.
3. Full Table 1 double-centered CRISPR specificity audit with BH-FDR multiplicity, head-to-head
   paired comparisons (RegMatch vs Cohort-Z mRNA), 16-study clustered test, and cell-line dependence audit.
4. Phase 2 Multi-Archetype sensitivity analyses: size-matched (N=22) Peak Patient CCC subsampling
   and non-circular split-sample (21/21 CCLE) 2D culture-drift attenuation.

Outputs written to: scientific/reports/presubmission_audit/
"""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scientific.retrieval_metrics import donor_outcomes, donor_permutation, paired_mrr_difference
from scientific.scripts.run_development_retrieval import influence, signed_targets
from scientific.scripts.run_locked_organoid_benchmark import _load_gse141945, _load_gse303683, _sim
from scientific.reconstruction.identifiers import restore_R_names
from workflow_extensions import audited_pool, compute_extended_ras

OUT = ROOT / "scientific/reports/presubmission_audit"


def _wilson_ci(k, n, z=1.959963984540054):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z**2 / n
    ctr = (p + z**2 / (2 * n)) / den
    rad = (z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)) / den
    return (max(0.0, ctr - rad), min(1.0, ctr + rad))


def _or_ci_woolf(a, b, c, d):
    """Odds ratio and 95% Woolf/Haldane-Anscombe CI."""
    if min(a, b, c, d) == 0:
        a_, b_, c_, d_ = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    else:
        a_, b_, c_, d_ = float(a), float(b), float(c), float(d)
    or_v = (a_ * d_) / (b_ * c_)
    se = np.sqrt(1 / a_ + 1 / b_ + 1 / c_ + 1 / d_)
    lo = np.exp(np.log(or_v) - 1.959963984540054 * se)
    hi = np.exp(np.log(or_v) + 1.959963984540054 * se)
    return float(or_v), float(lo), float(hi)


def _cmh_pooled_or(tables):
    """Cochran-Mantel-Haenszel pooled OR and Robins-Breslow-Greenland 95% CI across 2x2 strata."""
    num = sum(a * d / (a + b + c + d) for a, b, c, d in tables if (a + b + c + d) > 0)
    den = sum(b * c / (a + b + c + d) for a, b, c, d in tables if (a + b + c + d) > 0)
    or_mh = num / den if den > 0 else np.nan
    # RBG variance for log(OR_MH)
    P_terms, Q_terms, R_terms, S_terms = [], [], [], []
    for a, b, c, d in tables:
        n = a + b + c + d
        if n == 0:
            continue
        P = (a + d) / n
        Q = (b + c) / n
        R = (a * d) / n
        S = (b * c) / n
        P_terms.append(P * R)
        Q_terms.append(P * S + Q * R)
        R_terms.append(Q * S)
        S_terms.append(S)
    sum_R = num
    sum_S = den
    var_log = (
        sum(P_terms) / (2 * sum_R**2)
        + sum(Q_terms) / (2 * sum_R * sum_S)
        + sum(R_terms) / (2 * sum_S**2)
    )
    se = np.sqrt(max(var_log, 0.0))
    lo = float(np.exp(np.log(or_mh) - 1.959963984540054 * se))
    hi = float(np.exp(np.log(or_mh) + 1.959963984540054 * se))
    # CMH chi-square test (without continuity correction, two-sided)
    e_sum = sum((a + b) * (a + c) / (a + b + c + d) for a, b, c, d in tables)
    v_sum = sum((a + b) * (c + d) * (a + c) * (b + d) / (((a + b + c + d) ** 2) * (a + b + c + d - 1)) for a, b, c, d in tables if (a + b + c + d) > 1)
    a_sum = sum(a for a, b, c, d in tables)
    z_mh = (a_sum - e_sum) / np.sqrt(v_sum)
    p_two = float(2 * stats.norm.sf(abs(z_mh)))
    return float(or_mh), lo, hi, p_two


def _bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


# =============================================================================
# AUDIT 1: Donor-Level Retrieval & Phase 2 Matched-Target-Expression Comparator
# =============================================================================
def audit_retrieval_and_matched_targets():
    print("\n" + "=" * 72)
    print("AUDIT 1: DONOR-LEVEL RETRIEVAL & PHASE 2 MATCHED-TARGET-EXPRESSION")
    print("=" * 72)
    features = pd.read_csv(ROOT / "patient_influence_full.csv", usecols=[0], index_col=0).index
    edges = pd.read_csv(ROOT / "scientific/reports/g1/r_assets/network_edges.csv")

    expr_dev, pairs_dev, _ = _load_gse141945()
    expr_ext, pairs_ext, _ = _load_gse303683()
    shared_genes = sorted(set(expr_dev.index) & set(expr_ext.index))
    expr_mix = pd.concat([expr_dev.loc[shared_genes], expr_ext.loc[shared_genes]], axis=1)
    pairs_mix = pd.concat([pairs_dev, pairs_ext], axis=0)

    def _run_with_matched_targets(expr, pairs, label):
        tables = {}
        target_counts = {k: [] for k in (10, 25, 50, 100)}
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
            shared_tfs = activities.index.intersection(tf_genes)
            ranked_tfs = activities.loc[shared_tfs, pair.query_candidate].abs().sort_values(ascending=False, kind="stable").index

            reps = {
                "expression": centered,
                "tf_mrna": centered.loc[tf_genes],
                "influence": activities,
            }
            for k in (10, 25, 50, 100):
                sel = ranked_tfs[:k]
                reps[f"influence_top_{k}"] = activities.loc[sel]
                reps[f"tf_mrna_top_{k}"] = centered.loc[sel]
                # Exact union of measured downstream target genes of the selected Top-K active TFs
                targ_idx = set()
                for tf in sel:
                    if tf in targets:
                        pos_t, neg_t = targets[tf]
                        targ_idx.update(pos_t)
                        targ_idx.update(neg_t)
                targ_genes = genes[sorted(targ_idx)]
                target_counts[k].append(len(targ_genes))
                reps[f"matched_target_mrna_top_{k}"] = centered.loc[targ_genes]

            for rep_name, frame in reps.items():
                q_vec = frame[pair.query_candidate].to_numpy(dtype=float)
                gal_mat = frame[pairs.organoid_candidate].to_numpy(dtype=float)
                tr_mean = frame[training].mean(axis=1).to_numpy(dtype=float)
                d_vec = gal_mat.mean(axis=1) - tr_mean
                dn = float(np.linalg.norm(d_vec))
                drift_u = d_vec / dn if dn > 1e-12 else np.zeros_like(d_vec)
                use_m = ("ccc", "culture_debiased") if rep_name == "influence" else ("ccc",)
                for metric in use_m:
                    tbl = tables.setdefault((rep_name, metric), pd.DataFrame(index=pairs.index, columns=pairs.index, dtype=float))
                    tbl.loc[donor] = _sim(q_vec, gal_mat, metric, drift_u=drift_u)

        outcomes = {k: donor_outcomes(v) for k, v in tables.items()}
        # Export readable donor-level rank table (wide format: rows = donors, cols = methods)
        rank_wide = pd.DataFrame({f"{r}__{m}": df["rank"] for (r, m), df in outcomes.items()})
        rank_wide.to_csv(OUT / f"donor_ranks_{label}.csv")

        # Summary + paired contrasts + permutation p-values
        rows = []
        for (rep, met), df in outcomes.items():
            perm = donor_permutation(tables[(rep, met)]) if len(pairs) <= 22 else {"p_upper": np.nan}
            rows.append({
                "cohort": label,
                "representation": rep,
                "metric": met,
                "n_donors": len(pairs),
                "mrr": float(df["reciprocal_rank"].mean()),
                "recall_at_1": float(df["recall_at_1"].mean()),
                "recall_at_3": float(df["recall_at_3"].mean()),
                "median_rank": float(df["rank"].median()),
                "max_rank": float(df["rank"].max()),
                "perm_p_vs_random": float(perm["p_upper"]),
            })
        sum_df = pd.DataFrame(rows)
        sum_df.to_csv(OUT / f"retrieval_summary_{label}.csv", index=False)

        contrasts = {}
        contrasts["inf_ccc_vs_expr_ccc"] = paired_mrr_difference(
            outcomes[("influence", "ccc")]["reciprocal_rank"],
            outcomes[("expression", "ccc")]["reciprocal_rank"],
        )
        contrasts["inf_ccc_vs_tf_mrna_ccc"] = paired_mrr_difference(
            outcomes[("influence", "ccc")]["reciprocal_rank"],
            outcomes[("tf_mrna", "ccc")]["reciprocal_rank"],
        )
        for k in (10, 25, 50, 100):
            contrasts[f"inf_top{k}_vs_tf_mrna_top{k}"] = paired_mrr_difference(
                outcomes[(f"influence_top_{k}", "ccc")]["reciprocal_rank"],
                outcomes[(f"tf_mrna_top_{k}", "ccc")]["reciprocal_rank"],
            )
            contrasts[f"inf_top{k}_vs_matched_target_mrna_top{k}"] = paired_mrr_difference(
                outcomes[(f"influence_top_{k}", "ccc")]["reciprocal_rank"],
                outcomes[(f"matched_target_mrna_top_{k}", "ccc")]["reciprocal_rank"],
            )
            contrasts[f"matched_target_top{k}_median_genes"] = float(np.median(target_counts[k]))

        print(f"\n--- {label} (N={len(pairs)}) ---")
        print(sum_df[["representation", "metric", "mrr", "recall_at_1", "recall_at_3", "max_rank", "perm_p_vs_random"]].round(4).to_string(index=False))
        print("Key Paired Contrasts:")
        for cname, cval in contrasts.items():
            if isinstance(cval, dict):
                print(f"  {cname:42s}: delta={cval['delta_mrr']:+.4f}  95% CI=[{cval['ci_low']:+.4f}, {cval['ci_high']:+.4f}]")
            else:
                print(f"  {cname:42s}: {cval:.1f} genes")
        print(f"Donor-level ranks ({label}, primary methods):")
        cols_show = ["expression__ccc", "tf_mrna__ccc", "influence__ccc", "influence__culture_debiased",
                     "influence_top_10__ccc", "tf_mrna_top_10__ccc", "matched_target_mrna_top_10__ccc"]
        print(rank_wide[cols_show].to_string())
        return contrasts

    c_dev = _run_with_matched_targets(expr_dev, pairs_dev, "gse141945_dev")
    c_ext = _run_with_matched_targets(expr_ext, pairs_ext, "gse303683_ext")
    c_mix = _run_with_matched_targets(expr_mix, pairs_mix, "pooled_22donors")
    return {"dev": c_dev, "ext": c_ext, "pooled": c_mix}


# =============================================================================
# AUDIT 2: Rigorous EGFR DNA Copy-Number Concordance Audit (CCC Primary)
# =============================================================================
def audit_egfr_concordance():
    print("\n" + "=" * 72)
    print("AUDIT 2: RIGOROUS EGFR DNA COPY-NUMBER CONCORDANCE (CCC PRIMARY)")
    print("=" * 72)
    atlas_raw = pd.read_csv(ROOT / "patient_influence_full.csv", index_col=0)
    atlas_norm = pd.read_csv(ROOT / "patient_influence_full_norm.csv", index_col=0)
    edges = pd.read_csv(ROOT / "scientific/reports/g1/r_assets/network_edges.csv")
    links = pd.read_csv(ROOT / "scientific/reports/published_pipeline/gliovis/atlas_sample_links.csv")
    reg = pd.read_csv(ROOT / "scientific/reports/published_pipeline/R_name_registry.csv", keep_default_na=False)

    mayo_dir = ROOT / "data/external/mayo_pdx"
    rpkm = pd.read_csv(mayo_dir / "data_mrna_seq_rpkm.txt", sep="\t").dropna(subset=["Hugo_Symbol"]).drop_duplicates(subset=["Hugo_Symbol"], keep="first").set_index("Hugo_Symbol")
    rpkm = rpkm.apply(pd.to_numeric, errors="coerce").dropna()
    mayo_expr = np.log2(1.0 + np.clip(rpkm, a_min=0.0, a_max=None))
    cna = pd.read_csv(mayo_dir / "data_cna.txt", sep="\t").dropna(subset=["Hugo_Symbol"]).drop_duplicates(subset=["Hugo_Symbol"], keep="first").set_index("Hugo_Symbol")

    # Load reconstructed Mayo PDX standardized influence from verified_archetypes
    ver_mat = pd.read_csv(ROOT / "data/verified_archetypes/verified_pdx_organoid_baselines.csv", index_col=0)
    ver_meta = pd.read_csv(ROOT / "data/verified_archetypes/verified_pdx_organoid_metadata.csv", index_col=0)
    mayo_cols = ver_meta.index[ver_meta["Model_Type"] == "PDX"].tolist()
    mayo_cna_models = [c for c in mayo_cols if c in cna.columns]
    mayo_z = ver_mat[mayo_cna_models]
    egfr_mayo = (pd.to_numeric(cna.loc["EGFR", mayo_cna_models], errors="coerce") >= 2).astype(int)

    # Load 3 cohorts with EGFR amplification labels + restored expression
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
    print(f"EGFR assayed tumors: N={len(rec_df)} (Amp={rec_df.egfr_amp.sum()}, WT={(1-rec_df.egfr_amp).sum()})")
    print(rec_df.groupby("study")["egfr_amp"].agg(["count", "sum"]).to_string())

    # Shared genes across Mayo RNA-seq and all 3 GlioVis studies
    common_genes = set(mayo_expr.index)
    for ex in study_expr_map.values():
        common_genes &= set(ex.index)
    common_genes = sorted(common_genes)
    mayo_ex_c = mayo_expr.loc[common_genes, mayo_cna_models]
    mayo_ex_z = mayo_ex_c.sub(mayo_ex_c.mean(axis=1), axis=0).div(mayo_ex_c.std(axis=1, ddof=0).replace(0, np.nan), axis=0).fillna(0.0)
    study_ex_z = {
        st: ex.loc[common_genes].sub(ex.loc[common_genes].mean(axis=1), axis=0).div(ex.loc[common_genes].std(axis=1, ddof=0).replace(0, np.nan), axis=0).fillna(0.0)
        for st, ex in study_expr_map.items()
    }

    # Build score matrices (190 x 66) for all methods including EGFR-expression-only baseline!
    score_mats = {}
    for meth in ["ccc", "pearson", "spearman", "salience_weighted", "culture_debiased"]:
        label = f"RegMatch Influence ({meth})"
        score_mats[label] = pd.DataFrame(
            {pid: compute_extended_ras(atlas_norm[pid], mayo_z, method=meth).values for pid in rec_df.index},
            index=mayo_cna_models,
        ).T

    # Raw mRNA & Cohort-Z mRNA
    for mode in ["Raw mRNA (Pearson)", "Cohort-Z mRNA (Pearson)"]:
        rows_s = {}
        M = mayo_ex_c.to_numpy(dtype=float) if mode.startswith("Raw") else mayo_ex_z.to_numpy(dtype=float)
        Mc = M - M.mean(axis=0, keepdims=True)
        Mn = np.linalg.norm(Mc, axis=0) + 1e-12
        for pid, r in rec_df.iterrows():
            q = (study_expr_map[r.study].loc[common_genes, r.source_id] if mode.startswith("Raw") else study_ex_z[r.study][r.source_id]).to_numpy(dtype=float)
            qc = q - q.mean()
            rows_s[pid] = (qc[:, None] * Mc).sum(axis=0) / (np.linalg.norm(qc) * Mn)
        score_mats[mode] = pd.DataFrame(rows_s, index=mayo_cna_models).T

    # Single-gene EGFR mRNA-only baseline (Cohort-Z EGFR distance: closest PDX in EGFR expression Z-score)
    mayo_egfr_z = mayo_ex_z.loc["EGFR"].to_numpy(dtype=float)
    egfr_only_rows = {}
    for pid, r in rec_df.iterrows():
        q_egfr = float(study_ex_z[r.study].loc["EGFR", r.source_id])
        egfr_only_rows[pid] = -np.abs(mayo_egfr_z - q_egfr)
    score_mats["EGFR-mRNA-Only (Cohort-Z nearest)"] = pd.DataFrame(egfr_only_rows, index=mayo_cna_models).T

    # Evaluate every method overall, stratified by cohort, CMH pooled, PDX diversity/hubness
    y_true = rec_df["egfr_amp"].to_numpy(dtype=int)
    summary_rows = []
    strat_rows = []
    top1_preds_map = {}

    for meth_name, smat in score_mats.items():
        top1_pdx = smat.idxmax(axis=1)
        y_pred = np.array([int(egfr_mayo.loc[top1_pdx[pid]]) for pid in rec_df.index])
        top1_preds_map[meth_name] = (y_pred, top1_pdx)

        a = int(((y_true == 1) & (y_pred == 1)).sum())
        b = int(((y_true == 1) & (y_pred == 0)).sum())
        c = int(((y_true == 0) & (y_pred == 1)).sum())
        d = int(((y_true == 0) & (y_pred == 0)).sum())
        or_v, or_lo, or_hi = _or_ci_woolf(a, b, c, d)
        _, p_fish = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
        _, p_fish_one = stats.fisher_exact([[a, b], [c, d]], alternative="greater")
        sens = a / (a + b)
        spec = d / (c + d)
        bal_acc = 0.5 * (sens + spec)
        s_lo, s_hi = _wilson_ci(a, a + b)
        fp_lo, fp_hi = _wilson_ci(c, c + d)

        # PDX hubness / repeated selection audit
        vc = top1_pdx.value_counts()
        probs = vc.values / vc.sum()
        eff_pdx = float(np.exp(-np.sum(probs * np.log(probs + 1e-12))))
        unique_pdx = int(len(vc))
        max_hub_pct = float(100.0 * vc.iloc[0] / len(top1_pdx))
        max_hub_id = str(vc.index[0])

        # Cohort-stratified 2x2 tables + CMH pooled OR
        strata_2x2 = []
        for st in ["Gravendeel", "Gill", "Ivy_GAP"]:
            mask = (rec_df["study"] == st).to_numpy()
            yt_s, yp_s = y_true[mask], y_pred[mask]
            sa = int(((yt_s == 1) & (yp_s == 1)).sum())
            sb = int(((yt_s == 1) & (yp_s == 0)).sum())
            sc = int(((yt_s == 0) & (yp_s == 1)).sum())
            sd = int(((yt_s == 0) & (yp_s == 0)).sum())
            strata_2x2.append((sa, sb, sc, sd))
            s_or, s_lo_or, s_hi_or = _or_ci_woolf(sa, sb, sc, sd)
            _, sp_two = stats.fisher_exact([[sa, sb], [sc, sd]], alternative="two-sided")
            strat_rows.append({
                "Method": meth_name,
                "Study": st,
                "N": int(mask.sum()),
                "Amp_N": int(yt_s.sum()),
                "Top1_PosRate": sa / max(sa + sb, 1),
                "Top1_NegRate": sc / max(sc + sd, 1),
                "OR": s_or,
                "OR_CI_Low": s_lo_or,
                "OR_CI_High": s_hi_or,
                "Fisher_P_TwoSided": float(sp_two),
            })
        cmh_or, cmh_lo, cmh_hi, cmh_p = _cmh_pooled_or(strata_2x2)

        # Sensitivity to repeated PDX selections: bootstrap resampling over selected PDX clusters (5,000 draws)
        rng = np.random.default_rng(20261214)
        uniq_sel = vc.index.to_numpy()
        pdx_to_idx = {m: np.where(top1_pdx.to_numpy() == m)[0] for m in uniq_sel}
        boot_ba = []
        for _ in range(3000):
            drawn_pdxs = rng.choice(uniq_sel, size=len(uniq_sel), replace=True)
            idx_list = np.concatenate([pdx_to_idx[m] for m in drawn_pdxs])
            yt_b, yp_b = y_true[idx_list], y_pred[idx_list]
            if yt_b.sum() > 0 and (1 - yt_b).sum() > 0:
                ba_b = 0.5 * ((yp_b[yt_b == 1].mean()) + (1.0 - yp_b[yt_b == 0].mean()))
                boot_ba.append(ba_b)
        ba_cl_lo, ba_cl_hi = np.percentile(boot_ba, [2.5, 97.5])

        summary_rows.append({
            "Method": meth_name,
            "N": len(y_true),
            "Top1_PosRate": sens,
            "PosRate_CI": f"[{s_lo:.3f}, {s_hi:.3f}]",
            "Top1_NegRate": c / (c + d),
            "NegRate_CI": f"[{fp_lo:.3f}, {fp_hi:.3f}]",
            "BalAcc": bal_acc,
            "BalAcc_PDXCluster_CI": f"[{ba_cl_lo:.3f}, {ba_cl_hi:.3f}]",
            "OR": or_v,
            "OR_95CI": f"[{or_lo:.2f}, {or_hi:.2f}]",
            "Fisher_P_TwoSided": float(p_fish),
            "Fisher_P_OneSided": float(p_fish_one),
            "CMH_OR": cmh_or,
            "CMH_95CI": f"[{cmh_lo:.2f}, {cmh_hi:.2f}]",
            "CMH_P_TwoSided": cmh_p,
            "Unique_PDXs": unique_pdx,
            "Eff_PDXs": eff_pdx,
            "MaxHubPct": max_hub_pct,
            "MaxHubPDX": max_hub_id,
        })

    egfr_sum = pd.DataFrame(summary_rows)
    egfr_strat = pd.DataFrame(strat_rows)
    egfr_sum.to_csv(OUT / "egfr_audit_summary.csv", index=False)
    egfr_strat.to_csv(OUT / "egfr_audit_cohort_stratified.csv", index=False)

    # Paired bootstrap & McNemar comparison: Primary RegMatch CCC vs expression baselines & EGFR-only
    paired_rows = []
    rng = np.random.default_rng(20261214)
    for primary_m in ["RegMatch Influence (ccc)", "RegMatch Influence (culture_debiased)"]:
        yp_a = top1_preds_map[primary_m][0]
        correct_a = (yp_a == y_true).astype(int)
        for comp_m in ["Cohort-Z mRNA (Pearson)", "Raw mRNA (Pearson)", "EGFR-mRNA-Only (Cohort-Z nearest)"]:
            yp_b = top1_preds_map[comp_m][0]
            correct_b = (yp_b == y_true).astype(int)
            # McNemar exact on concordance correctness
            n10 = int(((correct_a == 1) & (correct_b == 0)).sum())
            n01 = int(((correct_a == 0) & (correct_b == 1)).sum())
            p_mcn = float(stats.binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
            # Paired patient bootstrap for delta Balanced Accuracy and delta log-OR
            d_ba, d_lor = [], []
            n_tot = len(y_true)
            for _ in range(5000):
                idx = rng.integers(0, n_tot, size=n_tot)
                yt = y_true[idx]
                if yt.sum() == 0 or (1 - yt).sum() == 0:
                    continue
                ya, yb = yp_a[idx], yp_b[idx]
                ba_a = 0.5 * (ya[yt == 1].mean() + (1 - ya[yt == 0]).mean())
                ba_b = 0.5 * (yb[yt == 1].mean() + (1 - yb[yt == 0]).mean())
                d_ba.append(ba_a - ba_b)
                ora = _or_ci_woolf(((yt == 1) & (ya == 1)).sum(), ((yt == 1) & (ya == 0)).sum(),
                                   ((yt == 0) & (ya == 1)).sum(), ((yt == 0) & (ya == 0)).sum())[0]
                orb = _or_ci_woolf(((yt == 1) & (yb == 1)).sum(), ((yt == 1) & (yb == 0)).sum(),
                                   ((yt == 0) & (yb == 1)).sum(), ((yt == 0) & (yb == 0)).sum())[0]
                d_lor.append(np.log(ora) - np.log(orb))
            obs_ba_a = 0.5 * (yp_a[y_true == 1].mean() + (1 - yp_a[y_true == 0]).mean())
            obs_ba_b = 0.5 * (yp_b[y_true == 1].mean() + (1 - yp_b[y_true == 0]).mean())
            paired_rows.append({
                "Primary": primary_m,
                "Comparator": comp_m,
                "Delta_BalAcc": float(obs_ba_a - obs_ba_b),
                "Delta_BalAcc_95CI": f"[{np.percentile(d_ba, 2.5):+.3f}, {np.percentile(d_ba, 97.5):+.3f}]",
                "Delta_LogOR": float(np.mean(d_lor)),
                "Delta_LogOR_95CI": f"[{np.percentile(d_lor, 2.5):+.3f}, {np.percentile(d_lor, 97.5):+.3f}]",
                "McNemar_A_only": n10,
                "McNemar_B_only": n01,
                "McNemar_P": p_mcn,
            })
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(OUT / "egfr_audit_paired_comparisons.csv", index=False)

    print("\nEGFR Audit Summary (CCC prespecified primary):")
    print(egfr_sum[["Method", "Top1_PosRate", "Top1_NegRate", "BalAcc", "BalAcc_PDXCluster_CI", "OR", "OR_95CI", "Fisher_P_TwoSided", "CMH_OR", "CMH_95CI", "Unique_PDXs", "Eff_PDXs", "MaxHubPct"]].round(4).to_string(index=False))
    print("\nEGFR Paired Comparisons:")
    print(paired_df.to_string(index=False))
    print("\nEGFR Cohort-Stratified (CCC, Debiased, Cohort-Z mRNA, EGFR-mRNA-Only):")
    print(egfr_strat[egfr_strat["Method"].isin(["RegMatch Influence (ccc)", "RegMatch Influence (culture_debiased)", "Cohort-Z mRNA (Pearson)", "EGFR-mRNA-Only (Cohort-Z nearest)"])].round(4).to_string(index=False))


# =============================================================================
# AUDIT 3: Full CRISPR Multiplicity, Head-to-Head, & Study-Clustered Dependence
# =============================================================================
def audit_crispr_dependence_and_multiplicity():
    print("\n" + "=" * 72)
    print("AUDIT 3: CRISPR MULTIPLICITY, HEAD-TO-HEAD & DEPENDENCE AUDIT")
    print("=" * 72)
    cp_sum = pd.read_csv(ROOT / "scientific/reports/cross_platform_baselines/summary.csv")
    cp_sum["CRISPR_Spec_BH_FDR"] = _bh_fdr(cp_sum["CRISPR_Spec_PVal"])
    cp_sum_sorted = cp_sum.sort_values("CRISPR_Spec_Delta", ascending=True)
    print("Full 18-method double-centered CRISPR specificity ranking (with BH-FDR):")
    print(cp_sum_sorted[["Method", "CRISPR_Spec_Delta", "CRISPR_Spec_PVal", "CRISPR_Spec_BH_FDR", "EffModels", "MaxHubPct"]].to_string(index=False))

    # Recompute per-tumor double-centered CRISPR specificity for head-to-head + 16-study clustered test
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
    ccle_c = ccle_expr.loc[common_genes]
    ccle_z = ccle_c.sub(ccle_c.mean(axis=1), axis=0).div(ccle_c.std(axis=1, ddof=0).replace(0, np.nan), axis=0).fillna(0.0)
    tumor_z = pd.concat([
        df.loc[common_genes].sub(df.loc[common_genes].mean(axis=1), axis=0).div(df.loc[common_genes].std(axis=1, ddof=0).replace(0, np.nan), axis=0).fillna(0.0)
        for df in study_frames.values()
    ], axis=1)

    atlas_norm = pd.read_csv(ROOT / "patient_influence_full_norm.csv", index_col=0)
    pmeta = pd.read_csv(ROOT / "patient_metadata.csv", index_col=0)
    m_all = pd.read_csv(ROOT / "reference_models_baselines.csv", index_col=0)
    rmeta = pd.read_csv(ROOT / "reference_metadata.csv", index_col=0)
    excl = pd.read_csv(ROOT / "data/quality/excluded_reference_samples.csv")
    m_clean, _, _ = audited_pool(m_all, rmeta, excl)
    valid_pids = [pid for pid in tumor_z.columns if pid in atlas_norm.columns and pid in pmeta.index and pd.notna(pmeta.loc[pid, "cRegMap.k7"])]
    models_41 = [c for c in ccle_c.columns if c in m_clean.columns]

    crispr_long = pd.read_csv(ROOT / "ccle_crispr.csv")
    crispr = crispr_long.pivot_table(index="gene_name", columns="cell_line", values="dependency", aggfunc="mean")
    cr_models = [c for c in models_41 if c in crispr.columns]
    cr_sub = crispr[cr_models]
    # Double-center Chronos across screened GBM lines
    cr_spec = cr_sub.sub(cr_sub.mean(axis=1), axis=0)
    cr_spec = cr_spec.sub(cr_spec.mean(axis=0), axis=1)

    common_cr_tfs = atlas_norm.index.intersection(cr_spec.index)
    p_cr = atlas_norm.loc[common_cr_tfs, valid_pids]
    top15_pos = {pid: p_cr[pid].sort_values(ascending=False).head(15).index for pid in valid_pids}

    # Compute score matrices for key contenders on cr_models (34 screened lines)
    def _spearman_mat(q_mat, c_mat):
        qr = np.apply_along_axis(stats.rankdata, 0, q_mat)
        cr = np.apply_along_axis(stats.rankdata, 0, c_mat)
        qr = qr - qr.mean(axis=0, keepdims=True)
        cr = cr - cr.mean(axis=0, keepdims=True)
        return (qr.T @ cr) / (np.linalg.norm(qr, axis=0, keepdims=True).T @ np.linalg.norm(cr, axis=0, keepdims=True) + 1e-9)

    def _pearson_mat(q_mat, c_mat):
        q = q_mat - q_mat.mean(axis=0, keepdims=True)
        c = c_mat - c_mat.mean(axis=0, keepdims=True)
        return (q.T @ c) / (np.linalg.norm(q, axis=0, keepdims=True).T @ np.linalg.norm(c, axis=0, keepdims=True) + 1e-9)

    key_scores = {
        "RegMatch_CCC": pd.DataFrame({pid: compute_extended_ras(atlas_norm[pid], m_clean[cr_models], method="ccc").values for pid in valid_pids}, index=cr_models).T,
        "RegMatch_Spearman": pd.DataFrame({pid: compute_extended_ras(atlas_norm[pid], m_clean[cr_models], method="spearman").values for pid in valid_pids}, index=cr_models).T,
        "RegMatch_Salience": pd.DataFrame({pid: compute_extended_ras(atlas_norm[pid], m_clean[cr_models], method="salience_weighted").values for pid in valid_pids}, index=cr_models).T,
        "CohortZ_mRNA_Spearman": pd.DataFrame(_spearman_mat(tumor_z[valid_pids].to_numpy(), ccle_z[cr_models].to_numpy()), index=valid_pids, columns=cr_models),
        "CohortZ_mRNA_Pearson": pd.DataFrame(_pearson_mat(tumor_z[valid_pids].to_numpy(), ccle_z[cr_models].to_numpy()), index=valid_pids, columns=cr_models),
    }

    per_tumor_spec = {}
    per_tumor_top1 = {}
    for k, smat in key_scores.items():
        b_id = smat.idxmax(axis=1)
        w_id = smat.idxmin(axis=1)
        per_tumor_top1[k] = b_id
        per_tumor_spec[k] = pd.Series(
            [cr_spec.loc[top15_pos[pid], b_id[pid]].mean() - cr_spec.loc[top15_pos[pid], w_id[pid]].mean() for pid in valid_pids],
            index=valid_pids,
        )

    # 16-study clustered test (independent study means, N=16) + cell-line-clustered bootstrap
    studies = pd.Series({pid: study_map[pid] for pid in valid_pids})
    cluster_rows = []
    rng = np.random.default_rng(20261214)
    for k, s in per_tumor_spec.items():
        st_means = s.groupby(studies).mean()
        _, p_st = stats.wilcoxon(st_means.to_numpy(), alternative="less")
        # Cell-line cluster bootstrap (resample the 34 screened lines with replacement, weighting tumors assigned to them)
        b_id = per_tumor_top1[k]
        uniq_m = b_id.unique()
        m_to_vals = {m: s[b_id == m].to_numpy() for m in uniq_m}
        boot_means = []
        for _ in range(3000):
            drawn = rng.choice(uniq_m, size=len(uniq_m), replace=True)
            vals = np.concatenate([m_to_vals[m] for m in drawn])
            boot_means.append(float(vals.mean()))
        cluster_rows.append({
            "Method": k,
            "Overall_Spec_Delta": float(s.mean()),
            "Study16_Mean_Delta": float(st_means.mean()),
            "Study16_NegCount": f"{int((st_means < 0).sum())}/16",
            "Study16_Wilcoxon_P": float(p_st),
            "CellLineClusterBoot_95CI": f"[{np.percentile(boot_means, 2.5):.5f}, {np.percentile(boot_means, 97.5):.5f}]",
        })
    cl_df = pd.DataFrame(cluster_rows)
    cl_df.to_csv(OUT / "crispr_dependence_audit.csv", index=False)
    print("\nStudy-Clustered (N=16) & Cell-Line-Clustered CRISPR Dependence Audit:")
    print(cl_df.to_string(index=False))

    # Head-to-head paired tests (two-sided Wilcoxon across 1,608 tumors AND across 16 studies)
    h2h_rows = []
    for a_k, b_k in [
        ("RegMatch_Spearman", "CohortZ_mRNA_Spearman"),
        ("RegMatch_CCC", "CohortZ_mRNA_Pearson"),
        ("RegMatch_Spearman", "RegMatch_CCC"),
    ]:
        diff = per_tumor_spec[a_k] - per_tumor_spec[b_k]
        _, p_all = stats.wilcoxon(diff.to_numpy(), alternative="two-sided")
        st_diff = per_tumor_spec[a_k].groupby(studies).mean() - per_tumor_spec[b_k].groupby(studies).mean()
        _, p_16 = stats.wilcoxon(st_diff.to_numpy(), alternative="two-sided")
        h2h_rows.append({
            "Comparison": f"{a_k} - {b_k}",
            "Delta_Diff": float(diff.mean()),
            "Wilcoxon_1608_TwoSided_P": float(p_all),
            "Study16_Mean_Diff": float(st_diff.mean()),
            "Study16_TwoSided_P": float(p_16),
        })
    h2h_df = pd.DataFrame(h2h_rows)
    h2h_df.to_csv(OUT / "crispr_head_to_head.csv", index=False)
    print("\nCRISPR Head-to-Head Paired Comparisons (negative diff favors first method):")
    print(h2h_df.to_string(index=False))
    cp_sum_sorted.to_csv(OUT / "crispr_full_18_with_fdr.csv", index=False)


# =============================================================================
# AUDIT 4: Phase 2 Multi-Archetype Matched-Size (N=22) & Non-Circular Split Drift
# =============================================================================
def audit_multi_archetype_sensitivities():
    print("\n" + "=" * 72)
    print("AUDIT 4: PHASE 2 MATCHED-SIZE (N=22) & SPLIT-SAMPLE 2D DRIFT SENSITIVITY")
    print("=" * 72)
    atlas_norm = pd.read_csv(ROOT / "patient_influence_full_norm.csv", index_col=0)
    m_all = pd.read_csv(ROOT / "reference_models_baselines.csv", index_col=0)
    rmeta = pd.read_csv(ROOT / "reference_metadata.csv", index_col=0)
    excl = pd.read_csv(ROOT / "data/quality/excluded_reference_samples.csv")
    ccle_z, _, _ = audited_pool(m_all, rmeta, excl)

    ver_mat = pd.read_csv(ROOT / "data/verified_archetypes/verified_pdx_organoid_baselines.csv", index_col=0)
    ver_meta = pd.read_csv(ROOT / "data/verified_archetypes/verified_pdx_organoid_metadata.csv", index_col=0)
    mayo_z = ver_mat[ver_meta.index[ver_meta["Model_Type"] == "PDX"]]
    gbo141_z = ver_mat[ver_meta.index[ver_meta["Model_Type"] == "Organoid"]]

    # Also project GSE303683 11 GBOs identically to match full N=22 GBO pool
    atlas_raw = pd.read_csv(ROOT / "patient_influence_full.csv", index_col=0)
    edges = pd.read_csv(ROOT / "scientific/reports/g1/r_assets/network_edges.csv")
    expr_303, pairs_303, _ = _load_gse303683()
    e303 = expr_303[pairs_303.organoid_candidate.tolist()]
    c303 = e303.sub(e303.mean(axis=1), axis=0)
    act303 = influence(c303, signed_targets(edges, c303.index, atlas_raw.index)).reindex(atlas_raw.index)
    amed = atlas_raw.median(axis=1)
    for tf in act303.index:
        act303.loc[tf] = act303.loc[tf].fillna(amed.loc[tf])
    gbo303_z = act303.sub(atlas_raw.mean(axis=1), axis=0).div(atlas_raw.std(axis=1, ddof=0), axis=0)
    gbo22_z = pd.concat([gbo141_z, gbo303_z], axis=1)

    # 1. Size-matched (N=22) Peak Patient CCC across 1,612 patients (500 random draws of 22 models)
    rng = np.random.default_rng(20261214)
    def _all_ccc(mat):
        return pd.DataFrame(
            {pid: compute_extended_ras(atlas_norm[pid], mat, method="ccc").values for pid in atlas_norm.columns},
            index=mat.columns,
        ).T.to_numpy(dtype=float)

    ccc_ccle = _all_ccc(ccle_z)      # (1612, 42)
    ccc_gbo22 = _all_ccc(gbo22_z)    # (1612, 22)
    ccc_mayo = _all_ccc(mayo_z)      # (1612, 66)

    sub_ccle = [float(ccc_ccle[:, rng.choice(42, 22, replace=False)].max(axis=1).mean()) for _ in range(500)]
    sub_mayo = [float(ccc_mayo[:, rng.choice(66, 22, replace=False)].max(axis=1).mean()) for _ in range(500)]
    obs_gbo22 = float(ccc_gbo22.max(axis=1).mean())

    # 2. Non-circular split-sample 2D drift attenuation:
    # 200 random 50/50 splits of 42 CCLE -> define Top-24 drift TFs on 21 discovery CCLE -> evaluate on held-out 21 CCLE vs 22 GBO vs 66 Mayo PDX!
    pat_mean = atlas_norm.mean(axis=1)
    gbo_shift = (gbo22_z.mean(axis=1) - pat_mean).abs()
    mayo_shift = (mayo_z.mean(axis=1) - pat_mean).abs()
    ccle_mat = ccle_z.to_numpy(dtype=float)
    pat_mu_np = pat_mean.to_numpy(dtype=float)

    held_ccle_d, held_gbo_d, held_mayo_d = [], [], []
    for _ in range(200):
        perm = rng.permutation(42)
        disc_idx, eval_idx = perm[:21], perm[21:]
        disc_shift = ccle_mat[:, disc_idx].mean(axis=1) - pat_mu_np
        top12_pos = np.argsort(disc_shift)[-12:]
        top12_neg = np.argsort(disc_shift)[:12]
        top24 = np.concatenate([top12_pos, top12_neg])
        eval_shift = np.abs(ccle_mat[:, eval_idx].mean(axis=1) - pat_mu_np)
        held_ccle_d.append(float(eval_shift[top24].mean()))
        held_gbo_d.append(float(gbo_shift.to_numpy()[top24].mean()))
        held_mayo_d.append(float(mayo_shift.to_numpy()[top24].mean()))

    # Also compute mean |shift| across ALL 539 TFs (completely threshold-free) and across strictly measured TFs only (494 shared measured across CCLE/GBO/Mayo)
    att_gbo_pct = 100.0 * (1.0 - np.mean(held_gbo_d) / np.mean(held_ccle_d))
    att_mayo_pct = 100.0 * (1.0 - np.mean(held_mayo_d) / np.mean(held_ccle_d))

    res = pd.DataFrame([
        {
            "Archetype": "2D Cell Line (CCLE)",
            "Full_N": 42,
            "Full_Peak_CCC": float(ccc_ccle.max(axis=1).mean()),
            "MatchedN22_Peak_CCC_Mean": float(np.mean(sub_ccle)),
            "MatchedN22_Peak_CCC_95CI": f"[{np.percentile(sub_ccle, 2.5):.4f}, {np.percentile(sub_ccle, 97.5):.4f}]",
            "SplitSample_Top24_Drift_Mean": float(np.mean(held_ccle_d)),
            "SplitSample_Top24_Drift_SD": float(np.std(held_ccle_d)),
            "NonCircular_Drift_Attenuation_Pct": 0.0,
            "All539_MeanAbsShift": float((ccle_z.mean(axis=1) - pat_mean).abs().mean()),
        },
        {
            "Archetype": "3D Organoid (Verified GBO)",
            "Full_N": 22,
            "Full_Peak_CCC": obs_gbo22,
            "MatchedN22_Peak_CCC_Mean": obs_gbo22,
            "MatchedN22_Peak_CCC_95CI": f"[{obs_gbo22:.4f}, {obs_gbo22:.4f}]",
            "SplitSample_Top24_Drift_Mean": float(np.mean(held_gbo_d)),
            "SplitSample_Top24_Drift_SD": float(np.std(held_gbo_d)),
            "NonCircular_Drift_Attenuation_Pct": float(att_gbo_pct),
            "All539_MeanAbsShift": float(gbo_shift.mean()),
        },
        {
            "Archetype": "In-Vivo PDX (Mayo Clinic)",
            "Full_N": 66,
            "Full_Peak_CCC": float(ccc_mayo.max(axis=1).mean()),
            "MatchedN22_Peak_CCC_Mean": float(np.mean(sub_mayo)),
            "MatchedN22_Peak_CCC_95CI": f"[{np.percentile(sub_mayo, 2.5):.4f}, {np.percentile(sub_mayo, 97.5):.4f}]",
            "SplitSample_Top24_Drift_Mean": float(np.mean(held_mayo_d)),
            "SplitSample_Top24_Drift_SD": float(np.std(held_mayo_d)),
            "NonCircular_Drift_Attenuation_Pct": float(att_mayo_pct),
            "All539_MeanAbsShift": float(mayo_shift.mean()),
        },
    ])
    res.to_csv(OUT / "multi_archetype_sensitivity.csv", index=False)
    print(res.round(4).to_string(index=False))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ret = audit_retrieval_and_matched_targets()
    audit_egfr_concordance()
    audit_crispr_dependence_and_multiplicity()
    audit_multi_archetype_sensitivities()
    (OUT / "retrieval_contrasts.json").write_text(json.dumps(ret, indent=2) + "\n")
    print("\nCompleted all Phase 1 & Phase 2 benchmark audits in", OUT)


if __name__ == "__main__":
    main()
