"""Fair perturbation and noise-stability benchmark: RegMatch Influence vs. Full-Transcriptome Expression.

CRITICAL DESIGN PRINCIPLE:
Every perturbation is applied to the IDENTICAL raw/normalized gene-expression matrix BEFORE
computing BOTH representations (RegMatch Welch-t influence AND full-transcriptome expression
matching). No noise is injected post-hoc into influence scores.

Evaluates five realistic assay perturbation regimes across multiple random seeds:
  1. Additive Gaussian measurement noise (sigma in {0.25, 0.5, 1.0, 1.5, 2.0} x gene SD)
  2. Random gene dropout / missingness (p in {10%, 25%, 50%, 75%})
  3. Heavy-tailed outlier probe artifacts (f in {1%, 2%, 5%, 10%} genes spiked by +/- 8 SD)
  4. Low-expression detection-limit dropout (bottom q in {20%, 40%, 60%} genes floored per sample)
  5. Single-sample nonlinear/affine platform distortion (per-sample gain, offset, power warp)

Tested across two independent real settings:
  A. Multi-cohort cross-platform GlioVis tumors -> 41 CCLE cell lines
     (Gill RNA-seq, Bao RNA-seq, Rembrandt Affymetrix GPL570; N=372 tumors)
     Metrics: Top-1 Preservation (%), Top-5 Overlap (%), Candidate Rank Spearman rho
  B. Donor-matched tumor-to-organoid retrieval (LODO on GSE141945 N=11 and GSE303683 N=11)
     Metrics: Ground-truth Donor MRR, Recall@1 (%), Top-1 Preservation (%), Rank Spearman rho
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
from scientific.scripts.run_development_retrieval import signed_targets
from scientific.scripts.run_locked_organoid_benchmark import _load_gse141945, _load_gse303683

OUT = ROOT / "scientific/reports/perturbation_stability"


def _fast_welch_influence(centered_mat: np.ndarray, targets: dict, tf_order: list, min_per_side: int = 2) -> np.ndarray:
    """Fast vectorized Welch-t influence computation (T, N) supporting NaN masked genes.

    Note: `targets` from `signed_targets()` already maps tf -> [up_indices, down_indices].
    """
    n_tfs = len(tf_order)
    n_samp = centered_mat.shape[1]
    out = np.full((n_tfs, n_samp), np.nan, dtype=float)
    for ti, tf in enumerate(tf_order):
        if tf not in targets:
            continue
        pi, ni = targets[tf]
        if len(pi) < min_per_side or len(ni) < min_per_side:
            continue
        p = centered_mat[pi, :]
        n = centered_mat[ni, :]
        # Handle potential NaNs (random gene dropout)
        p_valid = np.isfinite(p)
        n_valid = np.isfinite(n)
        cp = p_valid.sum(axis=0)
        cn = n_valid.sum(axis=0)
        ok = (cp >= min_per_side) & (cn >= min_per_side)
        if not np.any(ok):
            continue
        # Fast path when no NaNs
        if np.all(p_valid) and np.all(n_valid):
            mp = p.mean(axis=0)
            mn = n.mean(axis=0)
            vp = p.var(axis=0, ddof=1)
            vn = n.var(axis=0, ddof=1)
            se = np.sqrt(vp / p.shape[0] + vn / n.shape[0])
            good = se > 1e-12
            out[ti, good] = (mp[good] - mn[good]) / se[good]
        else:
            p_sub = np.where(p_valid[:, ok], p[:, ok], np.nan)
            n_sub = np.where(n_valid[:, ok], n[:, ok], np.nan)
            mp = np.nanmean(p_sub, axis=0)
            mn = np.nanmean(n_sub, axis=0)
            vp = np.nanvar(p_sub, axis=0, ddof=1)
            vn = np.nanvar(n_sub, axis=0, ddof=1)
            se = np.sqrt(vp / cp[ok] + vn / cn[ok])
            vals = np.where(se > 1e-12, (mp - mn) / se, np.nan)
            out[ti, ok] = vals
    return out


def _score_matrix(q_mat: np.ndarray, c_mat: np.ndarray, metric: str = "ccc") -> np.ndarray:
    """Compute (Nq, Nc) similarity handling optional NaN features (e.g., masked genes)."""
    has_nan = not (np.all(np.isfinite(q_mat)) and np.all(np.isfinite(c_mat)))
    if not has_nan:
        if metric == "pearson":
            q = q_mat - q_mat.mean(axis=0, keepdims=True)
            c = c_mat - c_mat.mean(axis=0, keepdims=True)
            return (q.T @ c) / (np.linalg.norm(q, axis=0)[:, None] * np.linalg.norm(c, axis=0)[None, :] + 1e-9)
        if metric == "ccc":
            mq = q_mat.mean(axis=0)
            mc = c_mat.mean(axis=0)
            vq = q_mat.var(axis=0)
            vc = c_mat.var(axis=0)
            cov = ((q_mat - mq).T @ (c_mat - mc)) / q_mat.shape[0]
            return (2.0 * cov) / (vq[:, None] + vc[None, :] + (mq[:, None] - mc[None, :]) ** 2 + 1e-9)
        raise ValueError(metric)

    # Row-masked (identical mask across columns) fast path
    row_ok = np.all(np.isfinite(q_mat), axis=1) & np.all(np.isfinite(c_mat), axis=1)
    if row_ok.sum() >= 5 and np.all(np.isfinite(q_mat[row_ok])) and np.all(np.isfinite(c_mat[row_ok])):
        # Check if any sample had extra NaNs outside row_ok
        if np.all(np.isfinite(q_mat) == np.isfinite(q_mat[:, [0]])):
            return _score_matrix(q_mat[row_ok], c_mat[row_ok], metric=metric)

    # General per-query NaN handling
    nq, nc = q_mat.shape[1], c_mat.shape[1]
    res = np.zeros((nq, nc), dtype=float)
    c_fin = np.isfinite(c_mat)
    for i in range(nq):
        qi = q_mat[:, i]
        ok = np.isfinite(qi) & np.all(c_fin, axis=1)
        if ok.sum() < 5:
            continue
        qv = qi[ok]
        cm = c_mat[ok, :]
        if metric == "pearson":
            dq = qv - qv.mean()
            dc = cm - cm.mean(axis=0, keepdims=True)
            res[i] = (dq @ dc) / (np.linalg.norm(dq) * np.linalg.norm(dc, axis=0) + 1e-9)
        else:
            mq = qv.mean()
            mc = cm.mean(axis=0)
            vq = qv.var()
            vc = cm.var(axis=0)
            cov = ((qv - mq) @ (cm - mc)) / qv.shape[0]
            res[i] = (2.0 * cov) / (vq + vc + (mq - mc) ** 2 + 1e-9)
    return res


def _ranking_stability(clean_scores: np.ndarray, pert_scores: np.ndarray):
    """Compare clean (Nq, Nm) vs perturbed (Nq, Nm) rankings."""
    clean_top1 = np.argmax(clean_scores, axis=1)
    pert_top1 = np.argmax(pert_scores, axis=1)
    top1_agree = float(np.mean(clean_top1 == pert_top1))

    top5_ov = []
    rhos = []
    k = min(5, clean_scores.shape[1])
    for i in range(clean_scores.shape[0]):
        c5 = set(np.argsort(clean_scores[i])[::-1][:k])
        p5 = set(np.argsort(pert_scores[i])[::-1][:k])
        top5_ov.append(len(c5 & p5) / k)
        r = stats.spearmanr(clean_scores[i], pert_scores[i]).statistic
        rhos.append(float(r) if np.isfinite(r) else 0.0)
    return top1_agree, float(np.mean(top5_ov)), float(np.mean(rhos))


def _perturb_expression(expr_mat: np.ndarray, gene_sd: np.ndarray, kind: str, level: float, rng: np.random.Generator) -> np.ndarray:
    """Apply realistic assay perturbation to raw/log expression matrix (G, N)."""
    out = expr_mat.copy().astype(float)
    G, N = out.shape
    if kind == "gaussian_noise":
        noise = rng.normal(0.0, 1.0, size=(G, N)) * (level * gene_sd[:, None])
        return out + noise
    if kind == "random_dropout":
        # Mask p fraction of genes per sample (set to NaN -> excluded from both expression and regulons)
        mask = rng.random(size=(G, N)) < level
        out[mask] = np.nan
        return out
    if kind == "outlier_spikes":
        # Corrupt f fraction of genes per sample with heavy-tailed +/- 8 SD probe/PCR glitches
        mask = rng.random(size=(G, N)) < level
        signs = rng.choice([-1.0, 1.0], size=(G, N))
        spikes = signs * (8.0 * gene_sd[:, None])
        out[mask] = out[mask] + spikes[mask]
        return out
    if kind == "low_expr_dropout":
        # Floor bottom q fraction of genes per sample to the sample minimum (shallow depth / FFPE)
        for j in range(N):
            col = out[:, j]
            thresh = np.quantile(col, level)
            col[col <= thresh] = np.min(col)
            out[:, j] = col
        return out
    if kind == "platform_warp":
        # Per-sample affine + monotonic power distortion (level scales warp strength in [0, 1])
        for j in range(N):
            col = out[:, j]
            cmin = np.min(col)
            shifted = np.clip(col - cmin, 0.0, None)
            gain = float(np.exp(rng.uniform(-0.7 * level, 0.7 * level)))
            gamma = float(1.0 + rng.uniform(-0.35 * level, 0.35 * level))
            offset = float(rng.uniform(-3.0 * level, 3.0 * level))
            out[:, j] = gain * (shifted ** gamma) + offset
        return out
    raise ValueError(kind)


def run_ccle_stability(n_seeds: int = 15):
    print("\n" + "=" * 76)
    print("PART A: MULTI-COHORT TUMOR -> CCLE PERTURBATION STABILITY (Gill, Bao, Rembrandt)")
    print("=" * 76)
    reg = pd.read_csv(ROOT / "scientific/reports/published_pipeline/R_name_registry.csv", keep_default_na=False)
    links = pd.read_csv(ROOT / "scientific/reports/published_pipeline/gliovis/atlas_sample_links.csv")
    cw = pd.read_csv(ROOT / "scientific/reports/target_support/numeric_crosswalk.csv")
    named_cw = cw[cw["linkage_evidence"].str.contains("identifier match", case=False, na=False)].copy()
    ccle_expr_raw = pd.read_csv(ROOT / "scientific/reports/g1/r_assets/ccle_expression.csv", index_col=0)
    ccle_expr = ccle_expr_raw[named_cw["expression_id"].tolist()].copy()
    ccle_expr.columns = named_cw["stored_profile_id"].tolist()

    edges = pd.read_csv(ROOT / "scientific/reports/g1/r_assets/network_edges.csv")
    atlas_raw = pd.read_csv(ROOT / "patient_influence_full.csv", index_col=0)
    mu_a = atlas_raw.mean(axis=1).to_numpy(dtype=float)
    sd_a = atlas_raw.std(axis=1, ddof=0).to_numpy(dtype=float)
    tf_order = atlas_raw.index.tolist()

    # Load 3 representative high-coverage GlioVis cohorts (2 RNA-seq + 1 Affymetrix microarray)
    target_studies = ["Gill", "Bao", "Rembrandt"]
    study_frames = {}
    common_genes = set(ccle_expr.index)
    for st in target_studies:
        grp = links.query("study == @st")
        raw = pd.read_csv(ROOT / f"scientific/reports/published_pipeline/gliovis/{st}_expression.csv.gz", index_col=0)
        restored, _ = restore_R_names(raw, reg)
        sub = restored[grp["source_sample_id"].tolist()].copy()
        sub.columns = grp["atlas_id"].tolist()
        sub = sub.loc[np.isfinite(sub.to_numpy(dtype=float)).all(axis=1)]
        study_frames[st] = sub
        common_genes &= set(sub.index)

    common_genes = sorted(common_genes)
    gene_to_idx = {g: i for i, g in enumerate(common_genes)}
    targets = signed_targets(edges, pd.Index(common_genes), pd.Index(tf_order))
    tf_genes_idx = [gene_to_idx[g] for g in tf_order if g in gene_to_idx]

    ccle_raw = ccle_expr.loc[common_genes].to_numpy(dtype=float)
    ccle_mu = ccle_raw.mean(axis=1, keepdims=True)
    ccle_sd = np.where(ccle_raw.std(axis=1, ddof=0, keepdims=True) > 1e-12, ccle_raw.std(axis=1, ddof=0, keepdims=True), 1.0)
    ccle_centered = ccle_raw - ccle_mu
    ccle_z = ccle_centered / ccle_sd

    # Reconstruct CCLE influence on identical shared gene universe
    ccle_inf_raw = _fast_welch_influence(ccle_centered, targets, tf_order, min_per_side=2)
    valid_tfs = np.all(np.isfinite(ccle_inf_raw), axis=1)
    ccle_inf_z = (ccle_inf_raw - mu_a[:, None]) / sd_a[:, None]

    print(f"Cohorts: {target_studies} ({sum(df.shape[1] for df in study_frames.values())} tumors) x {ccle_raw.shape[1]} CCLE lines; {len(common_genes)} shared genes; {valid_tfs.sum()} TFs")

    perturbations = [
        ("gaussian_noise", [0.25, 0.50, 1.00, 1.50, 2.00]),
        ("random_dropout", [0.10, 0.25, 0.50, 0.75]),
        ("outlier_spikes", [0.01, 0.02, 0.05, 0.10]),
        ("low_expr_dropout", [0.20, 0.40, 0.60]),
        ("platform_warp", [0.50, 1.00]),
    ]

    # Precompute clean baselines per cohort
    clean_data = {}
    for st, df in study_frames.items():
        X = df.loc[common_genes].to_numpy(dtype=float)
        mu = X.mean(axis=1)
        sd = np.where(X.std(axis=1, ddof=0) > 1e-12, X.std(axis=1, ddof=0), 1.0)
        Xc = X - mu[:, None]
        Xz = Xc / sd[:, None]
        inf_raw = _fast_welch_influence(Xc, targets, tf_order, min_per_side=2)
        inf_z = (inf_raw - mu_a[:, None]) / sd_a[:, None]
        ok_tf = valid_tfs & np.all(np.isfinite(inf_z), axis=1)
        clean_scores = {
            "RegMatch Influence (CCC)": _score_matrix(inf_z[ok_tf], ccle_inf_z[ok_tf], "ccc"),
            "RegMatch Influence (Pearson)": _score_matrix(inf_z[ok_tf], ccle_inf_z[ok_tf], "pearson"),
            "Cohort-Z mRNA (Pearson)": _score_matrix(Xz, ccle_z, "pearson"),
            "Cohort-Z mRNA (CCC)": _score_matrix(Xz, ccle_z, "ccc"),
            "Raw mRNA (Pearson)": _score_matrix(X, ccle_raw, "pearson"),
            "TF-mRNA Cohort-Z (Pearson)": _score_matrix(Xz[tf_genes_idx], ccle_z[tf_genes_idx], "pearson"),
        }
        clean_data[st] = (X, mu, sd, ok_tf, clean_scores)

    rows = []
    for pkind, levels in perturbations:
        for lvl in levels:
            agg = {m: {"t1": [], "t5": [], "rho": []} for m in clean_data["Gill"][4].keys()}
            for seed in range(n_seeds):
                rng = np.random.default_rng(10000 + seed * 31 + int(lvl * 100))
                for st in target_studies:
                    X, mu, sd, ok_tf, clean_scores = clean_data[st]
                    Xp = _perturb_expression(X, sd, pkind, lvl, rng)
                    # Center/Z-score using clean cohort reference (realistic single-patient query with fixed cohort params)
                    Xpc = Xp - mu[:, None]
                    Xpz = Xpc / sd[:, None]
                    inf_p_raw = _fast_welch_influence(Xpc, targets, tf_order, min_per_side=2)
                    inf_p_z = (inf_p_raw - mu_a[:, None]) / sd_a[:, None]

                    pert_scores = {
                        "RegMatch Influence (CCC)": _score_matrix(inf_p_z[ok_tf], ccle_inf_z[ok_tf], "ccc"),
                        "RegMatch Influence (Pearson)": _score_matrix(inf_p_z[ok_tf], ccle_inf_z[ok_tf], "pearson"),
                        "Cohort-Z mRNA (Pearson)": _score_matrix(Xpz, ccle_z, "pearson"),
                        "Cohort-Z mRNA (CCC)": _score_matrix(Xpz, ccle_z, "ccc"),
                        "Raw mRNA (Pearson)": _score_matrix(Xp, ccle_raw, "pearson"),
                        "TF-mRNA Cohort-Z (Pearson)": _score_matrix(Xpz[tf_genes_idx], ccle_z[tf_genes_idx], "pearson"),
                    }
                    for mname, cs in clean_scores.items():
                        t1, t5, rho = _ranking_stability(cs, pert_scores[mname])
                        agg[mname]["t1"].append(t1)
                        agg[mname]["t5"].append(t5)
                        agg[mname]["rho"].append(rho)
            for mname, d in agg.items():
                rows.append({
                    "Dataset": "GlioVis_3Cohorts_CCLE",
                    "Perturbation": pkind,
                    "Level": lvl,
                    "Method": mname,
                    "Top1_Preservation_Mean": 100.0 * float(np.mean(d["t1"])),
                    "Top1_Preservation_SD": 100.0 * float(np.std(d["t1"])),
                    "Top5_Overlap_Mean": 100.0 * float(np.mean(d["t5"])),
                    "Rank_Rho_Mean": float(np.mean(d["rho"])),
                })

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT / "ccle_perturbation_stability.csv", index=False)
    for pkind in res_df["Perturbation"].unique():
        print(f"\n--- {pkind} (Top-1 Preservation % / Rank rho) ---")
        sub = res_df.query("Perturbation == @pkind").pivot(index="Method", columns="Level", values="Top1_Preservation_Mean")
        print(sub.round(1).to_string())
    return res_df


def run_organoid_stability(n_seeds: int = 20):
    print("\n" + "=" * 76)
    print("PART B: DONOR-MATCHED ORGANOID RETRIEVAL UNDER PERTURBATION (GSE141945 & GSE303683)")
    print("=" * 76)
    edges = pd.read_csv(ROOT / "scientific/reports/g1/r_assets/network_edges.csv")
    atlas_raw = pd.read_csv(ROOT / "patient_influence_full.csv", index_col=0)
    tf_order = atlas_raw.index.tolist()

    cohorts = [
        ("GSE141945", *_load_gse141945()[:2]),
        ("GSE303683", *_load_gse303683()[:2]),
    ]
    perturbations = [
        ("gaussian_noise", [0.0, 0.50, 1.00, 1.50, 2.00, 3.00]),
        ("random_dropout", [0.0, 0.25, 0.50, 0.75, 0.85]),
        ("outlier_spikes", [0.0, 0.01, 0.02, 0.05, 0.10]),
        ("low_expr_dropout", [0.0, 0.30, 0.50, 0.70]),
        ("platform_warp", [0.0, 0.50, 1.00]),
    ]

    rows = []
    for cname, expr, pairs in cohorts:
        q_cols = pairs["query_candidate"].tolist()
        g_cols = pairs["organoid_candidate"].tolist()
        donors = pairs.index.tolist()
        N = len(donors)

        # Precompute LODO training structures (fit strictly on N-1 unperturbed training tumors)
        fold_cache = []
        for idx, donor in enumerate(donors):
            train_cols = [c for j, c in enumerate(q_cols) if j != idx]
            fit = expr[train_cols]
            genes = fit.index[fit.var(axis=1) > 0].tolist()
            mu = fit.loc[genes].mean(axis=1).to_numpy(dtype=float)
            sd = fit.loc[genes].std(axis=1, ddof=0).to_numpy(dtype=float)
            sd = np.where(sd > 1e-12, sd, 1.0)
            gene_to_idx = {g: k for k, g in enumerate(genes)}
            targets = signed_targets(edges, pd.Index(genes), pd.Index(tf_order))
            tf_idx = [gene_to_idx[g] for g in tf_order if g in gene_to_idx]

            gal_raw = expr.loc[genes, g_cols].to_numpy(dtype=float)
            gal_c = gal_raw - mu[:, None]
            gal_z = gal_c / sd[:, None]
            gal_inf = _fast_welch_influence(gal_c, targets, tf_order, min_per_side=2)
            # Determine supported TFs from training tumors
            tr_c = fit.loc[genes].to_numpy(dtype=float) - mu[:, None]
            tr_inf = _fast_welch_influence(tr_c, targets, tf_order, min_per_side=2)
            med_tr = np.nanmedian(tr_inf, axis=1)
            supp = np.isfinite(med_tr)
            gal_inf_s = gal_inf[supp].copy()
            for r in range(gal_inf_s.shape[0]):
                m = ~np.isfinite(gal_inf_s[r])
                if np.any(m):
                    gal_inf_s[r, m] = med_tr[supp][r]

            q_raw = expr.loc[genes, q_cols[idx]].to_numpy(dtype=float)[:, None]
            fold_cache.append((idx, mu, sd, gene_to_idx, targets, tf_idx, supp, med_tr[supp], gal_raw, gal_c, gal_z, gal_inf_s, q_raw))

        # Helper to evaluate all N donors for a given perturbation seed
        def _eval_cohort(pkind, lvl, rng):
            mrrs = {m: [] for m in ["RegMatch Influence (CCC)", "RegMatch Influence (Pearson)", "Full Expression (CCC)", "Cohort-Z Expression (Pearson)", "Raw Expression (Pearson)"]}
            r1s = {m: [] for m in mrrs}
            score_mats = {m: np.zeros((N, N)) for m in mrrs}
            for (idx, mu, sd, g2i, targets, tf_idx, supp, med_s, gal_raw, gal_c, gal_z, gal_inf_s, q_raw) in fold_cache:
                qp = q_raw if lvl == 0.0 else _perturb_expression(q_raw, sd, pkind, lvl, rng)
                qpc = qp - mu[:, None]
                qpz = qpc / sd[:, None]
                qinf = _fast_welch_influence(qpc, targets, tf_order, min_per_side=2)[supp]
                nan_m = ~np.isfinite(qinf[:, 0])
                if np.any(nan_m):
                    qinf[nan_m, 0] = med_s[nan_m]

                sc = {
                    "RegMatch Influence (CCC)": _score_matrix(qinf, gal_inf_s, "ccc")[0],
                    "RegMatch Influence (Pearson)": _score_matrix(qinf, gal_inf_s, "pearson")[0],
                    "Full Expression (CCC)": _score_matrix(qpc, gal_c, "ccc")[0],
                    "Cohort-Z Expression (Pearson)": _score_matrix(qpz, gal_z, "pearson")[0],
                    "Raw Expression (Pearson)": _score_matrix(qp, gal_raw, "pearson")[0],
                }
                for m, vec in sc.items():
                    score_mats[m][idx] = vec
                    order = np.argsort(vec)[::-1]
                    rank = int(np.where(order == idx)[0][0]) + 1
                    mrrs[m].append(1.0 / rank)
                    r1s[m].append(1.0 if rank == 1 else 0.0)
            return mrrs, r1s, score_mats

        # Clean baseline
        _, _, clean_smats = _eval_cohort("gaussian_noise", 0.0, np.random.default_rng(0))

        for pkind, levels in perturbations:
            for lvl in levels:
                seeds = 1 if lvl == 0.0 else n_seeds
                agg = {m: {"mrr": [], "r1": [], "t1_stab": [], "rho": []} for m in clean_smats}
                for s in range(seeds):
                    rng = np.random.default_rng(50000 + s * 43 + int(lvl * 100))
                    mrrs, r1s, smats = _eval_cohort(pkind, lvl, rng)
                    for m in clean_smats:
                        t1_s, _, rho = _ranking_stability(clean_smats[m], smats[m])
                        agg[m]["mrr"].append(float(np.mean(mrrs[m])))
                        agg[m]["r1"].append(100.0 * float(np.mean(r1s[m])))
                        agg[m]["t1_stab"].append(100.0 * t1_s)
                        agg[m]["rho"].append(rho)
                for m, d in agg.items():
                    rows.append({
                        "Cohort": cname,
                        "Perturbation": pkind,
                        "Level": lvl,
                        "Method": m,
                        "MRR_Mean": float(np.mean(d["mrr"])),
                        "MRR_SD": float(np.std(d["mrr"])),
                        "Recall1_Mean": float(np.mean(d["r1"])),
                        "Top1_Preservation_Mean": float(np.mean(d["t1_stab"])),
                        "Rank_Rho_Mean": float(np.mean(d["rho"])),
                    })

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT / "organoid_perturbation_stability.csv", index=False)
    for cname in ["GSE141945", "GSE303683"]:
        print(f"\n=== {cname} Ground-Truth Donor MRR Under Perturbation ===")
        for pkind in res_df["Perturbation"].unique():
            sub = res_df.query("Cohort == @cname and Perturbation == @pkind").pivot(index="Method", columns="Level", values="MRR_Mean")
            print(f"\n[{cname} - {pkind}]")
            print(sub.round(3).to_string())
    return res_df


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ccle_df = run_ccle_stability(n_seeds=10)
    org_df = run_organoid_stability(n_seeds=15)
    summary = {
        "ccle_rows": len(ccle_df),
        "organoid_rows": len(org_df),
        "status": "completed",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\nSaved perturbation & stability results to", OUT)


if __name__ == "__main__":
    main()
