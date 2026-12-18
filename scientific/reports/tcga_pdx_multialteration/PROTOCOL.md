# Pre-Specified Protocol: TCGA-GBM to Mayo Clinic PDX Multi-Alteration Biological Concordance Benchmark

- **Protocol Status:** Locked prior to computing any method-specific recommendation scores or comparative outcomes
- **Lock Timestamp:** 2026-12-18
- **Random Seed (all bootstraps & null permutations):** `20261218`
- **Bootstrap Replicates:** `B = 5,000` (random null permutations: `10,000`)

---

## 1. Cohort Linkage, Sample Coverage, and Missingness Rules

### 1.1 Patient Cohort (TCGA-GBM)
- **Atlas source:** 518 unique expression-linked `TCGA_GBM` patients from `scientific/reports/published_pipeline/gliovis/atlas_sample_links.csv` (all 518 have `Histology == GBM`, finite expression across `12,693` genes in `TCGA_GBM_expression.csv.gz`, and published 539-TF atlas influence profiles in `patient_influence_full_norm.csv`).
- **Pre-scoring exclusions from atlas TCGA records:** 4 additional TCGA barcodes present in `patient_metadata.csv` (`TCGA-02-0006`, `TCGA-02-0037`, `TCGA-02-0055`, `TCGA-12-0615`) lack linked GlioVis expression/phenotype profiles and are excluded before any analysis.
- **Genomic source:** Official cBioPortal DataHub curated archive `gbm_tcga_pub2013` (Brennan *et al.*, *Cell* 2013; `data_cna.txt`, `data_mutations.txt`, `case_lists/cases_cna.txt`, `case_lists/cases_sequenced.txt`).
- **Exact ID mapping:** 1-to-1 primary tumor barcode match `<atlas_id>-01` (518/518 unique patients present in `data_clinical_sample.txt` as `-01` primary tumors; 0 multi-sample duplicates).
- **Assay coverage among the 518 unique TCGA-GBM patients:**
  - CNA assayed (`cases_cna.txt` and `data_cna.txt`): **499 / 518** (19 missing CNA strictly excluded on CNA endpoints).
  - WES sequenced (`cases_sequenced.txt`): **238 / 518** (280 missing WES strictly excluded on WES endpoints).
  - Both CNA and WES assayed: **230 / 518** (288 missing at least one assay strictly excluded on composite endpoints).
- **Independence from prior EGFR benchmark:** Zero patient overlap with the existing 190-tumor EGFR benchmark (`Gravendeel`, `Gill`, `Ivy GAP`).

### 1.2 Preclinical Model Cohort (Mayo Clinic GBM PDXs)
- **Model source:** Official cBioPortal DataHub archive `gbm_mayo_pdx_sarkaria_2019` (Vaubel *et al.*, *Clin. Cancer Res.* 2020) in `data/external/mayo_pdx/`.
- **Frozen candidate pool:** All **66** RNA-seq Mayo Clinic PDXs from `data/verified_archetypes/verified_pdx_organoid_baselines.csv` (`Model_Type == "PDX"`, `505/539` measured TFs, `19,548` finite RPKM genes).
- **Assay coverage among the 66 frozen RNA-seq PDXs:**
  - CNA assayed (`data_cna.txt`): **66 / 66** (0 missing).
  - WES variant calls present (`data_mutations.txt`): **58 / 66**.
  - **Uncallable WES exclusions (8 PDXs):** `Mayo-PDX-Sarkaria-201`, `228`, `231`, `232`, `238`, `242`, `245`, and `280A` have nonzero `TMB_NONSYNONYMOUS` in clinical metadata yet have no variant records in cBioPortal `data_mutations.txt`. These 8 models remain in the frozen 66-PDX matching pool so rankings never shift across endpoints, but are strictly treated as **uncallable (`NaN`)**—never imputed wild-type—for mutation-dependent endpoints (`PTEN_alt`, `TP53_mut`). Any query whose top-1 recommended PDX is uncallable on an endpoint is excluded from that endpoint's evaluation and explicitly counted in the exclusion audit table.

### 1.3 Strict Non-Imputation Rule
Missing or uncallable genomic measurements in either TCGA tumors or Mayo PDXs are **never** treated as wild-type (`0`). For composite (`homdel_or_mut`) events, **both** CNA and WES must be callable so that partial-assay missingness cannot bias prevalence.

---

## 2. Fixed Genomic Event Definitions (Identical Across TCGA & Mayo PDXs)
1. **High-level amplification (`amp`):** Discrete CNA value `>= +2` in `data_cna.txt` (numeric finite values only).
2. **Homozygous deletion (`homdel`):** Discrete CNA value `<= -2` in `data_cna.txt` (numeric finite values only).
3. **Protein-altering nonsynonymous somatic mutation (`mut`):** `>= 1` variant in `data_mutations.txt` with `Variant_Classification` in `{Missense_Mutation, Nonsense_Mutation, Frame_Shift_Del, Frame_Shift_Ins, In_Frame_Del, In_Frame_Ins, Splice_Site, Translation_Start_Site, Nonstop_Mutation}`, evaluated strictly on WES-assayed samples.
4. **Tumor-suppressor inactivation composite (`homdel_or_mut`):** (`CNA <= -2`) OR (`mut == 1`), evaluated strictly on samples assayed by both CNA and WES.

---

## 3. Canonical GBM Driver Panel and Pre-Specified Prevalence Filter
- **Prevalence eligibility criterion (locked prior to scoring):** Alteration prevalence in `[10.0%, 90.0%]` in **both** callable TCGA-GBM tumors and callable Mayo Clinic PDXs.
- **11 pre-specified canonical GBM drivers evaluated for eligibility:**

| Alteration | Gene | Event Type | TCGA Callable Pos / N (%) | Mayo PDX Callable Pos / N (%) | Eligible? | Exclusion Reason |
|---|---|---|---:|---:|:---:|---|
| `EGFR_amp` | *EGFR* | `amp` | 221 / 499 (44.3%) | 27 / 66 (40.9%) | **YES** | — |
| `CDKN2A_del` | *CDKN2A* | `homdel` | 286 / 499 (57.3%) | 45 / 66 (68.2%) | **YES** | — |
| `CDK4_amp` | *CDK4* | `amp` | 75 / 499 (15.0%) | 8 / 66 (12.1%) | **YES** | — |
| `PTEN_alt` | *PTEN* | `homdel_or_mut` | 68 / 230 (29.6%) | 26 / 58 (44.8%) | **YES** | — |
| `TP53_mut` | *TP53* | `mut` | 51 / 238 (21.4%) | 19 / 58 (32.8%) | **YES** | — |
| `PDGFRA_amp` | *PDGFRA* | `amp` | 68 / 499 (13.6%) | 1 / 66 (1.5%) | NO | Mayo PDX prevalence < 10% |
| `MDM2_amp` | *MDM2* | `amp` | 40 / 499 (8.0%) | 10 / 66 (15.2%) | NO | TCGA prevalence < 10% |
| `NF1_alt` | *NF1* | `homdel_or_mut` | 21 / 230 (9.1%) | 9 / 58 (15.5%) | NO | TCGA prevalence < 10% |
| `RB1_alt` | *RB1* | `homdel_or_mut` | 16 / 230 (7.0%) | 10 / 58 (17.2%) | NO | TCGA prevalence < 10% |
| `PIK3CA_mut` | *PIK3CA* | `mut` | 22 / 238 (9.2%) | 7 / 58 (12.1%) | NO | TCGA prevalence < 10% |
| `PIK3R1_mut` | *PIK3R1* | `mut` | 22 / 238 (9.2%) | 6 / 58 (10.3%) | NO | TCGA prevalence < 10% |

- **Locked eligible driver panel (`K = 5`):** `EGFR_amp`, `CDKN2A_del`, `CDK4_amp`, `PTEN_alt`, `TP53_mut`.

---

## 4. Primary and Secondary Endpoints
- **Single Primary Endpoint:** Macro-average per-alteration balanced accuracy across the `K = 5` eligible drivers:
  `Macro_BalAcc = (1/5) * sum_k BalAcc_k`, where `BalAcc_k = 0.5 * (TPR_k + TNR_k)`.
- **Primary Method Comparison:** Default `RegMatch Influence (CCC)` vs. validated `Celligner (Raw -> cPCA+MNN, Pearson)`.
- **Reference Baselines:**
  - `Random Baseline` (uniform random selection among callable PDXs; analytical expectation `0.500`, empirical 10,000-draw null distribution).
  - Compact expression references: `Cohort-Z mRNA (Pearson)` and `Raw mRNA (Pearson)` on the `11,960` shared finite genes.
- **Secondary Endpoints:**
  - Per-alteration balanced accuracy, sensitivity (top-1 positive rate in altered tumors), specificity (top-1 negative rate in unaltered tumors), Fisher's exact OR (with Woolf/Haldane 95% CI) and two-sided Fisher $p$-value, Benjamini–Hochberg FDR across the `K = 5` eligible drivers per method.
  - Paired RegMatch-vs-Celligner contrasts: $\Delta\text{BalAcc}_k$ and exact two-sided McNemar test ($n_{10}, n_{01}$) on tumors callable under both methods.
  - Recommendation diversity across all 518 TCGA-GBM queries: unique PDXs selected (out of 66), effective pool size ($\exp H$), and maximum single-PDX hub share (%).

---

## 5. Uncertainty and Dependence Structure
To account explicitly for (a) within-patient cross-alteration dependence and (b) repeated selection of the same PDX across patient queries, three distinct 95% bootstrap confidence intervals (`B = 5,000`, seed `20261218`) are reported for both the primary macro-average endpoint and per-alteration endpoints:
1. **Patient-level paired bootstrap:** Resamples the 518 unique TCGA patients with replacement, preserving cross-alteration correlation within each patient and paired method comparisons on the same resampled patients.
2. **PDX-cluster bootstrap:** Resamples the 66 Mayo Clinic PDXs with replacement and weights every tumor query by the bootstrap multiplicity of its top-1 recommended PDX (preserving repeated-PDX hub variance).
3. **Two-way (patient x PDX) cluster bootstrap:** Independently resamples both the 518 patients and the 66 PDXs in each draw, weighting tumor `i` matched to PDX `m` by `w_pat[i] * w_pdx[m]`, conservatively combining both sources of dependence.

---

## 6. Frozen Method Specifications (No Post-Hoc Tuning)
- **RegMatch Influence (CCC) [Primary]:** Published atlas standardized influence (`patient_influence_full_norm.csv`, 518 TCGA-GBM columns) matched against frozen 66 Mayo Clinic PDX standardized influence (`verified_pdx_organoid_baselines.csv`) using default Lin's CCC (`compute_extended_ras(..., method="ccc")`).
- **Celligner (Raw -> cPCA+MNN, Pearson) [Primary Comparator]:** Exact `celligner_align` from `scientific/scripts/benchmark_full_celligner.py` applied to raw $\log$-scale expression across the `11,960` shared finite genes (`TCGA_GBM_expression.csv.gz` restored via `R_name_registry.csv` vs. Mayo Clinic `log2(1 + RPKM)`), using Warren *et al.* (2021) defaults: `n_cpcs=4`, `n_hvg=1000`, `k_model=5`, `k_tumor=50`, `sigma=0.1`, `alpha=1.0`, scored via Pearson correlation.
- **Cohort-Z mRNA (Pearson) [Compact Reference]:** Per-gene $Z$-standardization within TCGA-GBM (518 tumors) and within Mayo Clinic PDXs (66 PDXs) over the same `11,960` shared genes, scored via Pearson correlation.
- **Raw mRNA (Pearson) [Compact Reference]:** Unstandardized raw expression over the same `11,960` shared genes, scored via Pearson correlation.
