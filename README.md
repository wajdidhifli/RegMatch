# RegMatch

RegMatch is a Python package and interactive Streamlit web application for recommending preclinical glioblastoma (GBM) models for individual patient tumors in master-regulator influence space.

Rather than comparing tumors and models directly across thousands of raw gene expression values, RegMatch represents samples as inferred activity profiles over 539 transcriptional regulators from the **GBM-CoRegNet** network and **GBM-cRegMap** reference atlas. For each query tumor, it ranks candidate experimental models and breaks down which regulators and downstream target programs agree or diverge between patient and model.

## Features

- **Patient-to-model matching:** Compares patient influence profiles against reference preclinical models using Lin's Concordance Correlation Coefficient (`CCC`, default), Pearson correlation, Spearman rank correlation, cosine similarity, Euclidean distance, salience-weighted correlation, or culture-debiased similarity.
- **Model panels:** Includes 1,612 primary GBM reference tumors and 42 curated CCLE GBM cell lines by default, with an option to include 66 Mayo Clinic GBM PDXs and 11 GSE141945 glioblastoma organoids (GBOs).
- **Regulator-level interpretation:** Visualizes patient-centered model rankings, score gaps, regulator subsampling stability, CCC correlation/scale decomposition (`ρ` vs `Cb`), top conserved vs. divergent regulators, and activated/repressed target genes in GBM-CoRegNet.
- **Functional and genomic context:** Displays DepMap CRISPR essentiality scores for screened cell lines alongside model annotations (such as Mayo PDX *EGFR* copy-number status) and an optional 2D UMAP projection over the 1,612-tumor atlas.
- **Custom uploads:** Accepts precomputed TF-influence tables or normalized log-expression matrices (CSV/TSV with HGNC gene symbols), projecting uploaded expression profiles into the 539-regulator influence space in pure Python.

## Quick Start

Requires **Python 3.12+** (compatible with Python 3.12–3.14 prebuilt wheels; tested on Python 3.12).

```bash
git clone https://github.com/wajdidhifli/RegMatch.git
cd RegMatch
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Run the test suite with:

```bash
python3 -m pytest -q
```

### Deploying on Streamlit Community Cloud

1. Set repository to **`wajdidhifli/RegMatch`**, branch **`main`**, and main file **`app.py`**.
2. Deploy using the default Python runtime (3.12–3.14 supported; installs from [`requirements.txt`](requirements.txt) with [`.streamlit/config.toml`](.streamlit/config.toml)).

## Repository Overview

| Path | Description |
| :--- | :--- |
| [`app.py`](app.py) | Interactive Streamlit application |
| [`core.py`](core.py), [`influence.py`](influence.py), [`recommendation.py`](recommendation.py), [`workflow_extensions.py`](workflow_extensions.py) | Influence projection, similarity scoring, ranking diagnostics, and candidate filtering |
| [`visualization.py`](visualization.py), [`validation.py`](validation.py), [`atlas_io.py`](atlas_io.py) | Decision plots, regulon comparisons, DepMap CRISPR lookup, and atlas loaders |
| `data/` | GBM-CoRegNet signed network (`data/network/`), curated PDX/GBO panels (`data/verified_archetypes/`), and reference manifests |
| `scientific/` | Scripts, cohort manifests, and saved outputs for retrieval, projection, perturbation stability, and baseline comparisons |
| `tests/` | Unit and regression tests |

Root CSV files (`patient_influence_full_norm.csv`, `reference_models_baselines.csv`, `patient_metadata.csv`, `reference_metadata.csv`, `ccle_crispr.csv`) hold the reference atlas, baseline model profiles, and dependency tables used by the app. Large raw external downloads (GlioVis `.Rds` archives and GEO/TCGA count matrices) are omitted via [`.gitignore`](.gitignore) and can be fetched with the helper scripts in `scientific/scripts/`.

## Note on Usage

The bundled network, tumor atlas, and reference models are specific to glioblastoma and are provided for research use. When combining published CCLE cell lines with reconstructed RNA-seq PDX and organoid panels, keep in mind that cross-panel differences in preprocessing and score dispersion can affect CCC magnitudes alongside biology; scale-invariant metrics (such as Pearson correlation) or single-model-type filtering are available directly in the sidebar.

## Foundational Methods

RegMatch builds directly on the regulatory network and influence frameworks introduced in:

- **GBM-cRegMap:** Bernhard *et al.*, *"A coregulatory influence map of glioblastoma heterogeneity and plasticity"*, *npj Precision Oncology* **9**, 110 (2025).
- **LatNet:** Dhifli *et al.*, *"Latent network-based representations for large-scale gene expression data analysis"*, *BMC Bioinformatics* **19** (Suppl 13), 466 (2019).
- **CoRegNet:** Nicolle *et al.*, *"CoRegNet: reconstruction and integrated analysis of co-regulatory networks"*, *Bioinformatics* **31**(18), 3066–3068 (2015).

## License

Apache License 2.0 (see [`LICENSE`](LICENSE)).
