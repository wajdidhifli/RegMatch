# Pre-Specified Protocol: Mayo Clinic PDX In Vivo Growth-Kinetics Validation of RegMatch Cell-Cycle Explanations

- **Protocol Status:** Locked prior to computing any phenotype correlations or near-tie outcome differences
- **Lock Timestamp:** 2026-12-18
- **Random Seed:** `20261218`
- **Bootstrap Replicates:** `B = 5,000` (Monte Carlo PDX-label permutations: `R = 10,000`)

---

## 1. Scientific Scope & Explicit Boundary
- **What this experiment tests:** Whether RegMatch's inferred **cell-cycle regulatory activity** predicts independently measured **model-specific in vivo tumor growth kinetics** across the 62 phenotyped Mayo Clinic GBM PDXs, and whether RegMatch's regulator-level discrepancy explanations distinguish faster- from slower-growing in vivo candidate PDXs among globally comparable recommendations.
- **What this experiment does NOT test:** Patient-to-model survival or functional concordance (TCGA patients do not have paired orthotopic PDX measurements). Results validate *model-level biological meaning of RegMatch's explanations*, not patient clinical outcome prediction.

---

## 2. Cohort, Model Pool, and Exclusions
- **Frozen Mayo Clinic PDX pool:** 66 RNA-seq PDXs in `data/verified_archetypes/verified_pdx_organoid_baselines.csv` (`Model_Type == "PDX"`).
- **Experimental phenotype source:** Vaubel *et al.* (*Clin. Cancer Res.* 2020, `PMC7056576`), Table S3B (`data/external/mayo_pdx/vaubel2020_supplements/NIHMS1546970-supplement-4.xlsx`).
- **Callable phenotyped models (`N = 62 / 66`, 93.9%):**
  - Primary outcome: `Days to Moribund Orthotopic` (days to reach moribund state after intracranial injection of 300,000 tumor cells; median 60.0 d, IQR 43.0–82.2 d, range 20–180 d).
  - Secondary outcome: `Days in Flank` (days to reach 2 cm subcutaneous tumor volume; median 60.0 d, IQR 30.0–90.0 d, range 20–189 d).
- **Strictly excluded missing PDXs (`4 / 66`, never imputed):** `Mayo-PDX-Sarkaria-238`, `Mayo-PDX-Sarkaria-242`, `Mayo-PDX-Sarkaria-245`, `Mayo-PDX-Sarkaria-280A` (missing both orthotopic and flank growth measurements in Table S3B).

---

## 3. Frozen 7-Regulator Cell-Cycle Program & Expression Controls
No regulator may be added, removed, or reweighted after inspecting outcomes.
1. **RegMatch Cell-Cycle Regulatory Activity (Primary Predictor):** Unweighted mean of standardized atlas-scale regulatory influence across the 7 predefined cell-cycle/proliferation TFs present in GBM-CoRegNet and Mayo PDXs:
   `["E2F1", "E2F7", "E2F8", "FOXM1", "MYBL2", "PLK1", "CDK1"]`.
2. **Control 1 — 7-TF Cell-Cycle mRNA Expression:** Unweighted mean of per-gene $Z$-scored $\log_2(1 + \text{RPKM})$ expression across the exact same 7 TFs computed across the 66 frozen Mayo PDXs.
3. **Control 2 — `MKI67` mRNA Expression:** Per-gene $Z$-scored $\log_2(1 + \text{RPKM})$ expression of canonical proliferation marker `MKI67` across the 66 frozen Mayo PDXs.

---

## 4. Primary Analysis: 62 Independent Mayo Clinic PDXs (Zero Pseudoreplication)
- **Primary Endpoint:** Spearman rank correlation ($\rho$) between **RegMatch Cell-Cycle Regulatory Activity** and **`Days to Moribund Orthotopic`** across the **`N = 62` independent phenotyped PDXs**.
- **Directional Biological Hypothesis:** Higher cell-cycle regulatory activity $\longrightarrow$ faster in vivo proliferation $\longrightarrow$ **shorter `Days to Moribund Orthotopic`** ($\rho < 0$).
- **Statistical Inference:**
  - Two-sided AND one-sided ($\rho < 0$) **10,000-draw Monte Carlo permutation $p$-values** (permuting `Days to Moribund Orthotopic` across the 62 PDXs; `p = (1 + b) / 10,001`).
  - **5,000-draw PDX bootstrap 95% CI** for $\rho$, plus Pearson $r$ on $\log_2(\text{Days})$ reported as a sensitivity descriptor.
  - **Paired predictor contrasts on the exact same 62 PDXs:** $\Delta\rho = \rho_{\text{RegMatch}} - \rho_{\text{Control}}$ against `7-TF mRNA` and against `MKI67 mRNA` with 5,000-draw paired PDX bootstrap 95% CIs and two-sided bootstrap $p$-values (more negative $\Delta\rho$ = stronger inverse association for RegMatch).
- **Secondary In Vivo Outcome:** Exact same analysis repeated for **`Days in Flank`** (`N = 62` independent PDXs).
- **Auxiliary Check (Model Quartiles):** Median and IQR of `Days to Moribund Orthotopic` and `Days in Flank` in Top-Quartile (`N = 16`) vs. Bottom-Quartile (`N = 16`) cell-cycle PDXs (two-sided Mann–Whitney $U$ test, plus Monte Carlo permutation).

---

## 5. Practical Demonstration: Near-Tie Patient-Query Analysis (PDX-Level Inference Only)
To illustrate practical utility in candidate selection without pseudoreplicating across the 518 TCGA-GBM queries:
- **Frozen recommendations:** Default `RegMatch Influence (CCC)` (518 TCGA-GBM atlas tumors $\times$ 66 Mayo PDXs) and frozen `Celligner (Raw -> cPCA+MNN, Pearson)` (exact parameters from `tcga_pdx_multialteration/protocol.json`: `n_cpcs=4, n_hvg=1000, k_model=5, k_tumor=50, sigma=0.1`).
- **Qualifying near-tie queries:** All queries with $\ge 2$ globally near-tied phenotyped PDXs (`|CCC - top1| <= 0.03`, both among the 62 callable PDXs) whose highest- vs. lowest-cell-cycle-influence candidates differ by $\ge 0.5$ SD in RegMatch cell-cycle activity.
- **Endpoints reported (for both `Days to Moribund Orthotopic` and `Days in Flank`):**
  1. **Unique-PDX-pair mean difference (primary de-duplicated near-tie metric):** Mean `Days(high-CC) - Days(low-CC)` across all **unique unordered PDX pairs** `{m_high, m_low}` appearing as near-ties (eliminating query-frequency pseudoreplication).
  2. **Query-weighted mean difference:** Mean `Days(high-CC) - Days(low-CC)` across qualifying TCGA queries, with uncertainty strictly anchored on **62-PDX cluster bootstrap 95% CIs (`B = 5,000`)** and **10,000 Monte Carlo permutations of the 62 PDX phenotype labels** (NO naive patient-level $p$-values!).
  3. **Expression controls on the exact same RegMatch near-tie pools:** Re-ordering the identical near-tie candidate sets by `7-TF mRNA` and by `MKI67 mRNA`.
  4. **Celligner comparison:** Applying RegMatch's cell-cycle explanation to Celligner's own near-tie candidate pools (`|r - top1| <= 0.03`), demonstrating what Celligner's global similarity score alone omits.
