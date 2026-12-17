import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# Import our custom RegMatch modules
from core import compute_ras
from visualization import (
    plot_regulatory_gap_bar,
    plot_regulatory_radar,
    plot_umap_projection,
    plot_bullseye_target,
    plot_candidate_waterfall,
    plot_ccc_decomposition,
)
from validation import BiologyValidator
from workflow_extensions import (
    file_signature,
    audited_pool,
    filter_candidates,
    scoring_features,
    ranking_sensitivity,
    evidence_table,
    scale_external_influence,
    reference_statistics_for_saved_space,
    prepare_influence_upload,
    patient_neighborhoods,
    public_model_metadata,
    nearest_reference_patients,
    compute_extended_ras,
    compute_ccc_decomposition,
    load_verified_archetype_extension,
    mixed_panel_compatibility_notice,
    project_expression_welch,
    attach_crispr_specificity,
)

st.set_page_config(page_title="RegMatch: Preclinical Model Recommendation", layout="wide", page_icon="🧬")

# --- UI Styling ---
st.markdown("""
    <style>
    .main {background-color: #f8f9fa;}
    .st-emotion-cache-1wivap2 {color: #2c3e50;}
    .metric-card {background: white; padding: 20px; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); margin-bottom: 20px;}
    </style>
""", unsafe_allow_html=True)

st.title("🧬 RegMatch: Interpretable Regulatory-Influence Matching for Preclinical Model Recommendation")
st.markdown("Reference glioblastoma (GBM) implementation for preclinical model recommendation using Master Regulator Influence profiles and Lin's CCC.")

import os
import numpy as np

# Resolve dynamic paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NETWORK_EDGES_PATH = os.path.join(BASE_DIR, "data", "network", "gbm_coregnet_edges.csv")


@st.cache_data
def load_network_edges(network_path):
    if not os.path.exists(network_path):
        return pd.DataFrame(columns=["regulator", "target", "sign"])
    return pd.read_csv(network_path).drop_duplicates(["regulator", "target", "sign"])

# --- Data Loading ---
@st.cache_data
def load_data(data_revision):
    # Load Normalized Patient Metacohort
    p_norm_path = os.path.join(BASE_DIR, "patient_influence_full_norm.csv")
    p_raw_path = os.path.join(BASE_DIR, "patient_influence_full.csv")
    patient_path = p_norm_path if os.path.exists(p_norm_path) else p_raw_path
    patient_df = pd.read_csv(patient_path, index_col=0)
    
    # Load Consolidated Clinical Reference Pool
    r_norm_path = os.path.join(BASE_DIR, "reference_models_baselines.csv")
    r_raw_path = os.path.join(BASE_DIR, "ccle_baselines.csv")
    ref_pool_path = r_norm_path if os.path.exists(r_norm_path) else r_raw_path
    ccle_df = pd.read_csv(ref_pool_path, index_col=0)
    
    # Load Biology Validator and Reference Metadata
    validator = BiologyValidator(
        crispr_path=os.path.join(BASE_DIR, "ccle_crispr.csv"), 
        ccle_subtypes_path=os.path.join(BASE_DIR, "ccle_subtypes.csv"), 
        patient_metadata_path=os.path.join(BASE_DIR, "patient_metadata.csv")
    )
    
    # Initialize Model Type Metadata if missing
    ref_meta_path = os.path.join(BASE_DIR, "reference_metadata.csv")
    if os.path.exists(ref_meta_path):
        reference_meta = pd.read_csv(ref_meta_path, index_col=0)
    else:
        # Default: All current CCLE lines are 'Cell Line'
        reference_meta = pd.DataFrame({"Model_Type": ["Cell Line"] * len(ccle_df.columns)}, index=ccle_df.columns)
        
    # Retain the multi-model architecture; exclude only the specifically audited invalid records.
    exclusions_path = os.path.join(BASE_DIR, "data", "quality", "excluded_reference_samples.csv")
    if os.path.exists(exclusions_path):
        ccle_df, reference_meta, excluded_count = audited_pool(
            ccle_df, reference_meta, pd.read_csv(exclusions_path))
    else:
        raise ValueError("The reference provenance exclusion report is missing.")
    # Stored model classes remain in source files, but are not used or displayed by this UI.
    validator.ccle_subtypes = public_model_metadata(reference_meta)
    # Match the primary benchmark. LN235 has a screen but no verified expression ID.
    screens = validator.crispr_df
    validator.specificity_matrix = screens.loc[
        screens.gene_name.isin(patient_df.index) & screens.cell_line.isin(ccle_df.columns)
        & screens.cell_line.ne("LN235")
    ].pivot_table(index="gene_name", columns="cell_line", values="dependency")
    projection_stats = reference_statistics_for_saved_space(
        pd.read_csv(p_raw_path, index_col=0), patient_df)


    # Anchor to shared GBM-CoRegNet atlas regulators (N=539)
    common_tfs = patient_df.index.intersection(ccle_df.index)
    patient_df = patient_df.loc[common_tfs]
    ccle_df = ccle_df.loc[common_tfs]
    
    st.sidebar.success(f"GBM-cRegMap Atlas: {patient_df.shape[1]:,} Patients · {len(common_tfs)} Regulators")
    
    return patient_df, ccle_df, validator, reference_meta, projection_stats

try:
    data_revision = file_signature([os.path.join(BASE_DIR, name) for name in [
        "patient_influence_full_norm.csv", "patient_influence_full.csv", "reference_models_baselines.csv",
        "ccle_baselines.csv", "reference_metadata.csv", "ccle_subtypes.csv", "patient_metadata.csv",
        "ccle_crispr.csv", "patient_reference_stats.csv", "data/quality/excluded_reference_samples.csv"]])
    patient_data, ccle_data, validator, reference_meta, projection_stats = load_data(data_revision)
except Exception as e:
    st.error(f"Data loading failed. Did you run the export scripts? Error: {e}")
    st.stop()

st.sidebar.caption("Default pool: 42 curated CCLE lines (614 mislabeled historical records excluded). Enable PDX & Organoid panels below.")
with st.expander("Reference provenance and exclusions"):
    exclusions_path = os.path.join(BASE_DIR, "data", "quality", "excluded_reference_samples.csv")
    exclusions = pd.read_csv(exclusions_path)
    st.write(f"{ccle_data.shape[1]} eligible CCLE reference profiles (614 mislabeled historical records excluded after metadata audit; optional Mayo PDX and GSE141945 GBO panels available in the sidebar).")
    st.dataframe(public_model_metadata(reference_meta), use_container_width=True)
    st.download_button("Download reference exclusion report", exclusions.to_csv(index=False),
                       file_name="RegMatch_Reference_Exclusions.csv", mime="text/csv")

@st.cache_resource
def get_patient_reference_manifold(metric: str, reference_revision):
    """
    Fits and caches the immutable human patient regulatory reference manifold.
    Enforces that candidate models are projected into the invariant human coordinate system.
    """
    try:
        import umap.umap_ as umap
    except ImportError:
        import umap

    p_norm_path = os.path.join(BASE_DIR, "patient_influence_full_norm.csv")
    p_raw_path = os.path.join(BASE_DIR, "patient_influence_full.csv")
    patient_path = p_norm_path if os.path.exists(p_norm_path) else p_raw_path
    patient_df = pd.read_csv(patient_path, index_col=0)

    p_sub = patient_df.dropna()
    reference_features = p_sub.index.tolist()

    reducer = umap.UMAP(n_neighbors=15, random_state=42, metric=metric)
    p_embedding = reducer.fit_transform(p_sub.T.values)
    return reducer, p_embedding, reference_features

@st.cache_data
def get_cached_umap(patient_data, ccle_data, query_vector, user_query, top_ccle_list, patient_meta, ccle_sub, selected_schema, umap_metric, reference_meta, show_all_models=False, model_neighborhoods=None, highlighted_patient_ids=None, inspected_model=None):
    """
    Caches model projection and figure generation.
    Reuses the pre-fitted reference manifold to avoid refitting when display controls change.
    """
    reference_revision = file_signature([os.path.join(BASE_DIR, name) for name in [
        "patient_influence_full_norm.csv", "patient_influence_full.csv"]])
    reducer, p_embedding, reference_features = get_patient_reference_manifold(umap_metric, reference_revision)
    
    # Use the complete fixed reference feature set; never refit per query.
    valid_common = [d for d in reference_features if d in patient_data.index and d in ccle_data.index and d in query_vector.index]
    
    if valid_common != reference_features:
        missing = sorted(set(reference_features) - set(valid_common))
        raise ValueError(f"Query/model profiles lack fixed-manifold features: {missing}. Ranking remains available on measured features.")
    p_sub = patient_data.loc[valid_common]
    c_sub = ccle_data.loc[valid_common]
    q_sub = query_vector.loc[valid_common]
    
    from visualization import plot_umap_projection
    return plot_umap_projection(
        p_sub, c_sub, q_sub,
        user_query, top_ccle_list, 
        patient_meta, ccle_sub,
        subtype_col=selected_schema,
        metric=umap_metric,
        reference_meta=reference_meta,
        fitted_reducer=reducer,
        precomputed_p_embedding=p_embedding,
        show_all_models=show_all_models, model_neighborhoods=model_neighborhoods,
        highlighted_patient_ids=highlighted_patient_ids, inspected_model=inspected_model
    )

# --- Initialize session state for custom queries ---
if 'external_influence' not in st.session_state:
    st.session_state.external_influence = None
if 'external_id' not in st.session_state:
    st.session_state.external_id = None
if 'external_matrix' not in st.session_state:
    st.session_state.external_matrix = None
    st.session_state.external_source = None

# --- Sidebar UI ---
with st.sidebar:
    st.header("Query Configuration")
    
    query_mode = st.radio("Query Source:", ["Research Cohort", "External Upload"])
    
    # Multi-Schema Selection
    schema_options = validator.patient_metadata.columns.tolist()
    # Default to cRegMap.k7 if available
    default_idx = schema_options.index("cRegMap.k7") if "cRegMap.k7" in schema_options else 0
    selected_schema = st.selectbox("Classification Schema:", options=schema_options, index=default_idx, help="Choose the molecular classification schema for context and labels.")
    
    if query_mode == "Research Cohort":
        patient_cols = patient_data.columns.tolist()
        default_pat_idx = patient_cols.index("GSM1185877") if "GSM1185877" in patient_cols else 0
        user_query = st.selectbox(
            "Select Patient Sample:",
            options=patient_cols,
            index=default_pat_idx,
            help="Illustrative GBM reference tumors: GSM1185877 (Mesenchymal-like) and GSM1185891 (Proneural-like).",
        )
        query_vector = patient_data[user_query]
        
    else:
        import io
        import hashlib
        input_scale = None
        input_kind = st.radio("Upload representation:", [
            "Precomputed TF influence", "Gene Expression Matrix (Pure Python Welch-t)"])
        is_influence = input_kind == "Precomputed TF influence"
        uploaded_file = st.file_uploader(
            "Upload CSV/TSV (Regulators in rows)" if is_influence else "Upload Expression CSV/TSV (HGNC genes in rows, samples in columns)",
            type=['csv', 'tsv'])
        if is_influence:
            example_cols = [c for c in ["GSM1185877", "GSM1185891"] if c in patient_data.columns] or patient_data.columns[:2].tolist()
            st.download_button(
                "Download example TF-influence CSV",
                patient_data[example_cols].to_csv().encode("utf-8"),
                file_name="RegMatch_Example_TF_Influence.csv",
                mime="text/csv",
            )
            scale_label = st.selectbox("Influence scale:", [
                "Already normalized with the saved atlas reference", "Unscaled influence from CoRegNet / Welch-t"])
            input_scale = "unscaled" if scale_label.startswith("Unscaled") else "reference_normalized"
            confirmed = st.checkbox("I confirm these are TF-influence profiles, not raw gene expression", value=False)
        else:
            confirmed = True
            st.info("Use normalized log-expression. Welch-t projection targets the 539 atlas regulators (within-cohort centered for multi-sample files; sample-wise rank-standardized for single-sample uploads). Reconstructed profiles are standardized onto the saved atlas scale.")
        source_key = (query_mode, input_kind, input_scale,
                      hashlib.sha256(uploaded_file.getvalue()).hexdigest() if uploaded_file is not None else None)
        project_requested = st.button("Load TF Influence" if is_influence else "Project into Influence Space",
                                      disabled=uploaded_file is None or not confirmed)
        if project_requested:
            st.session_state.external_matrix = None
            st.session_state.external_influence = None
            try:
                with st.spinner("Loading TF influence..." if is_influence else "Computing GBM-CoRegNet Welch-t regulatory influence..."):
                    matrix = pd.read_csv(io.BytesIO(uploaded_file.getvalue()),
                                         sep="\t" if uploaded_file.name.lower().endswith('.tsv') else ',', index_col=0)
                    if is_influence:
                        normalized = prepare_influence_upload(matrix, projection_stats, input_scale)
                        proj_note = "TF influence loaded on the saved atlas scale."
                    else:
                        inf_df, norm_mode = project_expression_welch(matrix, NETWORK_EDGES_PATH, min_targets=2)
                        normalized = scale_external_influence(inf_df, projection_stats)
                        n_measured = int(normalized.notna().any(axis=1).sum())
                        proj_note = f"Projected {n_measured}/539 GBM-CoRegNet atlas regulators via {norm_mode}."
                    st.session_state.external_matrix = normalized
                    st.session_state.external_source = source_key
                    st.success(proj_note)
            except (ValueError, OSError) as exc:
                st.error(str(exc))
        if st.session_state.external_matrix is None or st.session_state.external_source != source_key:
            st.info("Upload and load data above to generate recommendations.")
            st.stop()
        if is_influence and not confirmed:
            st.info("Confirm the TF-influence representation before proceeding.")
            st.stop()
        user_query = st.selectbox("Select Projected Sample:", st.session_state.external_matrix.columns)
        query_vector = st.session_state.external_matrix[user_query]
        st.session_state.external_influence = query_vector
        st.session_state.external_id = user_query
        st.info(f"Using sample: {user_query}")
        if not is_influence:
            st.warning(f"Exploratory projection with {query_vector.notna().sum()}/539 atlas regulators. Upload preprocessing differs from the donor-held-out benchmark. Rankings may change with the sample set.")

    # --- Phase 1: Search & Discovery ---
    st.markdown("---")
    st.subheader("Model Discovery")
    top_k_select = st.slider("Number of Models to Recommend", min_value=1, max_value=10, value=5)
    show_all_models = st.checkbox("Show all eligible models", value=True,
                                  help="On (default): display all eligible models alongside highlighted Top-K recommendations. Off: show Top-K only.")
    show_knn = st.checkbox("Show patient-neighborhood annotation (KNN)", value=False,
                           help="Optional annotation from high-dimensional reference-patient neighbors, not stored model assignments.")
    inspect_neighbors = st.checkbox("Inspect a model’s nearest reference patients", value=False,
                                    help="Highlight the actual high-dimensional neighbors and show their similarities and patient classes.")
    neighbor_k = st.slider("K nearest reference patients", min_value=3, max_value=100, value=15) if (show_knn or inspect_neighbors) else 15
    same_class_only = st.checkbox("Restrict to the patient's KNN neighborhood", value=False,
                                  help="Explicitly filters candidates by the optional KNN neighborhood. With this off, K changes annotations only.") if show_knn else False
    show_sensitivity = st.checkbox("Assess ranking sensitivity", value=True,
                                 help="Repeat the same ranking on 100 subsets of 80% of the selected regulators; this is not calibrated confidence.")
    
    st.markdown("---")
    st.subheader("Clinical Model Filter")
    include_verified_archetypes = st.checkbox(
        "Include exploratory PDX & Organoid panels (Mayo PDX N=66, GBO N=11)",
        value=False,
        help=(
            "Exploratory mixed-panel mode: appends provenance-verified Mayo Clinic GBM PDXs (Vaubel et al., 2020) "
            "and Jacob et al. (2020) 2-week GBM organoids reconstructed via Eq. (1) Welch-t influence "
            "and standardized to the saved atlas scale. Cross-panel ranks are exploratory due to "
            "dispersion/Cb differences between 2D CCLE and reconstructed PDX/GBO panels."
        ),
    )
    if include_verified_archetypes:
        try:
            ccle_data, reference_meta, _arch_counts = load_verified_archetype_extension(
                BASE_DIR, ccle_data, reference_meta
            )
            validator.ccle_subtypes = public_model_metadata(reference_meta)
            st.caption(
                "Added reconstructed panels: "
                + ", ".join(f"{k} (N={v})" for k, v in _arch_counts.items())
            )
        except (FileNotFoundError, ValueError) as exc:
            st.warning(f"Verified PDX/Organoid panel unavailable: {exc}")
    available_models = reference_meta['Model_Type'].unique().tolist()
    selected_models = st.multiselect("Included Model Types", available_models, default=available_models)

    with st.expander("Advanced Algorithm Settings"):
        st.info("Adjust the similarity metric, regulator subset, or optional 2D UMAP metric.")
        
        ras_metric = st.selectbox(
            "Affinity Metric (Ranking Table & Decision Plots)", 
            ["ccc", "pearson", "euclidean", "cosine", "salience_weighted", "spearman", "culture_debiased"], 
            index=0,
            help=(
                "ccc (Default): Lin's Concordance Correlation Coefficient — evaluates pattern correlation and amplitude agreement. "
                "pearson: Linear correlation (invariant to cross-platform amplitude shift). "
                "euclidean: Exponentially scaled negative Euclidean distance. "
                "cosine: Angular directional alignment. "
                "salience_weighted (Research): Weighted Pearson weighted by |patient TF influence| so extreme drivers dominate over noise. "
                "spearman (Research): Rank-based correlation robust to nonlinear platform compression. "
                "culture_debiased (Research): Pearson after orthogonalizing out the shared preclinical-vs-patient culture shift axis."
            )
        )

        umap_metric = st.selectbox(
            "Optional 2D UMAP Metric (Atlas View Only)", 
            ["correlation", "euclidean", "cosine"], 
            index=0,
            help=(
                "Applies only to the collapsed Optional Global 2D UMAP Atlas View. "
                "Ranking and decision plots strictly use the Affinity Metric above."
            )
        )
        
        st.markdown("---")
        use_all_regs = st.checkbox(f"Standard: Use Entire Network ({len(patient_data.index)} regulators)", value=True)
        if not use_all_regs:
            top_n_metric = st.number_input("Sensitivity: Top K Regulators for Search", min_value=1, max_value=500, value=50)
            per_class_metric = st.checkbox("Balance Actives/Repressors", value=True, help="Compute score using the K most positive AND K most negative drivers.")
        else:
            top_n_metric = None
            per_class_metric = False
            
        st.markdown("---")
        use_subtype_context = st.checkbox("Focus on Canonical Subtype Drivers", value=False, help="Restricts similarity check strictly to the top 50 Master Regulators defining the patient's molecular subtype (e.g. MES, PN).")

    # --- Phase 2: Detailed Reporting ---
    st.markdown("---")
    st.subheader("Detailed Analysis Settings")
    with st.expander("Report Customization"):
        st.info("Adjust the depth of the Regulatory Drift and Network Alignment charts.")
        top_n_regs_val = st.slider("Analysis Depth (Number of Drivers)", min_value=5, max_value=50, value=15, step=5, 
                                  help="Number of TFs to display in the Regulatory Drift and Radar plots.")

# --- Final query vector assignment & Recommendation ---
if query_mode == "Research Cohort":
    query_vector = patient_data[user_query]
elif st.session_state.external_influence is not None:
    query_vector = st.session_state.external_influence
    user_query = st.session_state.external_id
else:
    st.stop()

# Assign patient molecular class and display its provenance explicitly.
if user_query in validator.patient_metadata.index and query_mode == "Research Cohort":
    patient_sub = validator.patient_metadata.loc[user_query, selected_schema]
    class_source = "Stored research-cohort label"
else:
    from core import predict_subtype
    patient_sub = predict_subtype(query_vector, patient_data, validator.patient_metadata, subtype_col=selected_schema)
    class_source = "Nearest-centroid estimate (descriptive, not a calibrated probability)"
st.caption(f"{selected_schema}: {patient_sub} · {class_source}")
try:
    ccle_data_filtered = filter_candidates(ccle_data, reference_meta, selected_models,
                                           query_class=patient_sub, same_class=False, schema=selected_schema)
except ValueError as exc:
    st.warning(str(exc))
    st.stop()

# Optional annotations use patients only; no published model assignments enter this step.
model_neighborhoods = None
if show_knn:
    try:
        model_neighborhoods = patient_neighborhoods(ccle_data_filtered, patient_data,
            validator.patient_metadata, schema=selected_schema, k=neighbor_k)
        if same_class_only:
            eligible = model_neighborhoods.index[model_neighborhoods.KNN_Neighborhood.eq(patient_sub)]
            if len(eligible) == 0:
                raise ValueError("No models match the patient's KNN neighborhood. Disable the neighborhood filter to broaden the search.")
            ccle_data_filtered = ccle_data_filtered[eligible]
    except ValueError as exc:
        st.warning(str(exc))
        st.stop()

# Determine Subtype Context if requested
if use_subtype_context:
    from core import get_subtype_markers
    st.sidebar.info(f"Subtype feature context ({selected_schema}): **{patient_sub}**")

    markers_dict = get_subtype_markers(patient_data, validator.patient_metadata, subtype_col=selected_schema)
    canonical_regs = markers_dict.get(patient_sub, [])
    
    # Filter for search
    query_vector_search = query_vector.loc[query_vector.index.intersection(canonical_regs)]
    use_all_regs = False # Force subsetting
else:
    query_vector_search = query_vector

# Validate the active feature subset without changing the original affinity formula.
try:
    active_regulators, informative_models = scoring_features(query_vector_search, ccle_data_filtered,
        use_all=use_all_regs, top_n=top_n_metric, per_class=per_class_metric)
    ccle_data_filtered = ccle_data_filtered[informative_models]
except ValueError as exc:
    st.warning(str(exc))
    st.stop()

# Full-pool domain-shift vector used exclusively when 'culture_debiased' metric is chosen.
drift_axis = ccle_data.mean(axis=1) - patient_data.mean(axis=1)

# --- 1. Model Selection & Decision Landscape ---
st.header(f"Results for Patient: `{user_query}`")
compat_notice = mixed_panel_compatibility_notice(reference_meta, selected_models, ras_metric)
if compat_notice:
    st.warning(compat_notice)

# Pre-calculate exact high-dimensional affinity scores, Top-K rankings, and sensitivity
with st.spinner("Computing high-dimensional alignment..."):
    all_scores_series = compute_extended_ras(
        query_vector_search,
        ccle_data_filtered,
        method=ras_metric,
        use_all=use_all_regs,
        top_n=top_n_metric,
        per_class=per_class_metric,
        drift_axis=drift_axis,
    )
    ranked_full = all_scores_series.sort_values(ascending=False, kind="stable").to_frame()
    ranked_full["Rank"] = np.arange(1, len(ranked_full) + 1)
    top_matches = ranked_full.head(top_k_select)
    top_ccle_list = top_matches.index.tolist()
    sensitivity = (
        ranking_sensitivity(
            query_vector_search,
            ccle_data_filtered,
            method=ras_metric,
            use_all=use_all_regs,
            top_n=top_n_metric,
            per_class=per_class_metric,
            drift_axis=drift_axis,
        )
        if show_sensitivity
        else None
    )

inspected_model = None
inspected_neighbors = None
if inspect_neighbors:
    inspected_model = st.selectbox(
        "Model neighborhood to inspect:",
        options=ccle_data_filtered.columns.tolist() if show_all_models else top_ccle_list,
    )
    inspected_neighbors = nearest_reference_patients(
        ccle_data_filtered[inspected_model],
        patient_data,
        validator.patient_metadata,
        schema=selected_schema,
        k=neighbor_k,
    )

# 1a. Truthful Decision & Alignment Landscape (Replaces UMAP as primary visual)
with st.container():
    st.markdown("### 🎯 Model Selection & Alignment Landscape")
    land_tab1, land_tab2, land_tab3 = st.tabs([
        "Similarity-Based Radial Plot",
        "Candidate Score Waterfall",
        "CCC Decomposition (ρ vs Cb)",
    ])

    with land_tab1:
        try:
            fig_bullseye = plot_bullseye_target(
                query_vector_search,
                ccle_data_filtered,
                all_scores_series,
                top_ccle_list,
                reference_meta=public_model_metadata(reference_meta),
                metric_name=ras_metric,
                model_neighborhoods=model_neighborhoods,
                show_all_models=show_all_models,
                inspected_model=inspected_model,
                query_id=user_query,
            )
            b_col1, b_col2, b_col3 = st.columns([0.3, 2.4, 0.3])
            with b_col2:
                st.pyplot(fig_bullseye)
                plt.close(fig_bullseye)
            st.caption(
                f"Radial distance from the patient center is strictly affine in (−{ras_metric}): "
                f"Rank #1 is placed closest across all {len(active_regulators)} scoring regulators."
            )
        except Exception as e:
            st.error(f"Failed to generate similarity-based radial plot: {e}")

    with land_tab2:
        try:
            fig_waterfall = plot_candidate_waterfall(
                all_scores_series,
                top_ccle_list,
                reference_meta=public_model_metadata(reference_meta),
                metric_name=ras_metric,
                sensitivity_df=sensitivity,
                model_neighborhoods=model_neighborhoods,
                inspected_model=inspected_model,
                query_id=user_query,
            )
            w_col1, w_col2, w_col3 = st.columns([0.2, 2.6, 0.2])
            with w_col2:
                st.pyplot(fig_waterfall)
                plt.close(fig_waterfall)
            st.caption(
                "Shows exact score separation between Rank #1, the Top-K cutoff, and the remaining candidate pool."
            )
        except Exception as e:
            st.error(f"Failed to generate Candidate Waterfall: {e}")

    with land_tab3:
        try:
            decomp_df = compute_ccc_decomposition(
                query_vector_search,
                ccle_data_filtered,
                use_all=use_all_regs,
                top_n=top_n_metric,
                per_class=per_class_metric,
            )
            fig_decomp = plot_ccc_decomposition(
                decomp_df,
                top_ccle_list,
                reference_meta=public_model_metadata(reference_meta),
                model_neighborhoods=model_neighborhoods,
                inspected_model=inspected_model,
                query_id=user_query,
            )
            d_col1, d_col2, d_col3 = st.columns([0.3, 2.4, 0.3])
            with d_col2:
                st.pyplot(fig_decomp)
                plt.close(fig_decomp)
            st.caption(
                "Decomposes Lin's CCC into Pattern Correlation (ρ) and Scale/Offset Agreement (Cb). "
                "Highlights cross-platform variance shifts (Model/Patient SD ratio) even when ρ agrees."
            )
        except Exception as e:
            st.error(f"Failed to generate CCC decomposition plot: {e}")

    st.caption("Models are neutral by default. Optional colors describe KNN patient-neighborhood composition in influence space; they are not stored class assignments or calibrated probabilities.")

st.markdown("---")

# --- 2. Local Diagnostics & Selection ---
col1, col2 = st.columns([1, 1.5])

with col1:
    st.subheader("Top Recommended Models")
    # Additional evidence annotates the original score; it does not change ranking.
    display_matches = top_matches.join(public_model_metadata(reference_meta), how='left')
    if show_knn:
        display_matches = display_matches.join(model_neighborhoods)
    display_matches['Scoring_Regulators'] = len(active_regulators)
    display_matches['Eligible_Models'] = ccle_data_filtered.shape[1]
    if show_sensitivity and sensitivity is not None:
        display_matches = display_matches.join(sensitivity)
    st.dataframe(
        display_matches[[c for c in ['Affinity_Score', 'Top1_Stability', 'KNN_Neighborhood', 'Neighbor_Support', 'Model_Type', 'Processing_Regime', 'Source'] if c in display_matches]].style.background_gradient(cmap='Blues', subset=['Affinity_Score']), 
        use_container_width=True
    )
    st.download_button(
        label="📥 Download Recommendations (CSV)",
        data=display_matches.to_csv().encode('utf-8'),
        file_name=f"RegMatch_Recommendations_{user_query}.csv",
        mime="text/csv",
        key="download_recommendations_csv"
    )
    
    st.caption("Top-K is relative to the available candidates; rank alone does not establish an adequate experimental surrogate.")
    st.caption(f"{len(active_regulators)} scoring regulators; {ccle_data_filtered.shape[1]} eligible models. Rankings use regulatory affinity.")
    if show_sensitivity:
        st.caption("Stability measures sensitivity to regulator choice; it is not the probability that a model is biologically suitable.")
    import json
    settings = dict(query=user_query, schema=selected_schema, query_class=str(patient_sub), class_source=class_source,
                    metric=ras_metric, same_class_only=same_class_only, model_types=selected_models,
                    mixed_panel_exploratory=bool(compat_notice),
                    query_input_contract=(input_kind if query_mode == "External Upload" else query_mode),
                    influence_input_scale=(input_scale if query_mode == "External Upload" else None),
                    use_all=use_all_regs, top_n=top_n_metric, balance_signs=per_class_metric,
                    subtype_feature_focus=use_subtype_context, scoring_regulators=active_regulators.tolist(),
                    eligible_models=ccle_data_filtered.columns.tolist(), input_file_signature=data_revision, reference_std_ddof=0, show_all_models=show_all_models, patient_neighborhood_annotation=show_knn, neighbor_k=neighbor_k if (show_knn or inspect_neighbors) else None, inspected_model=inspected_model, neighborhood_metric="pearson" if (show_knn or inspect_neighbors) else None, sensitivity_resamples=100 if show_sensitivity else 0, seed=42)
    st.download_button("Download recommendation settings (JSON)", json.dumps(settings, indent=2),
                       file_name=f"RegMatch_Settings_{user_query}.json", mime="application/json")

    # Allow user to select which recommended model to analyze specifically
    selected_ccle = st.selectbox(
        "Select Model for In-Depth Validation:",
        options=top_matches.index.tolist(),
        index=0,
        help="Analyzing CRISPR dependency and regulatory drift for this specific model."
    )
    
    best_ccle = selected_ccle
    # Use ccle_data_filtered (the unified reference)
    best_ccle_vector = ccle_data_filtered[best_ccle]
    
    # --- Biological Validation View ---
    st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
    st.subheader("🔬 Biological Validation")
    
    st.markdown(f"**Selected Model:** `{best_ccle}`")
    st.markdown(f"**Patient class:** `{patient_sub}` ({selected_schema})")
    if show_knn:
        st.markdown("**Reference-patient neighborhood (optional):**")
        st.dataframe(model_neighborhoods.loc[[best_ccle]], use_container_width=True)
        st.caption("Unweighted votes among the nearest reference patients. Fractions are descriptive support, not a biological class assignment.")
    model_meta_pub = public_model_metadata(reference_meta)
    if best_ccle in model_meta_pub.index:
        meta_row = model_meta_pub.loc[best_ccle].dropna()
        if not meta_row.empty:
            st.caption(" · ".join(f"**{k}:** {v}" for k, v in meta_row.items()))
    st.markdown("**Measured model CRISPR evidence (Raw Chronos & Double-Centered Specificity):**")
    screened_query = query_vector[query_vector.index.isin(validator.specificity_matrix.index)].dropna()
    dependency_evidence = validator.validate_dependency_vulnerabilities(screened_query, best_ccle, top_n=15)
    if "Error" in dependency_evidence.columns:
        st.info(f"DepMap Achilles CRISPR screens apply to CCLE cell lines (34/42 screened); no DepMap CRISPR profile is available for `{best_ccle}`.")
    else:
        dependency_evidence = attach_crispr_specificity(dependency_evidence, validator.specificity_matrix, best_ccle)
        dependency_evidence = dependency_evidence.rename(columns={"Therapeutic_Target": "Below gene-effect cutoff (-0.5)"})
        st.dataframe(dependency_evidence, use_container_width=True)
        st.caption("Up to 15 screened regulators with the highest signed query influence. Model screens do not predict patient drug response.")
        if best_ccle in validator.specificity_matrix.columns:
            st.caption("Specificity_Score double-centers Chronos across 519 atlas regulators and 33 expression-verified screened lines. The benchmark compares the best and worst of these 33 lines.")
        else:
            st.caption("Raw Chronos only. LN235 lacks a verified expression match and is excluded from the specificity benchmark.")
    st.markdown("</div>", unsafe_allow_html=True)

# --- 3. Explainable AI / Local Visual Evidence ---
with col2:
    st.subheader(f"Local Comparison Analysis (vs. {best_ccle})")
    
    tab1, tab2, tab3 = st.tabs(["Regulatory Drift (Bar)", "Fidelity Overlap (Radar)", "Regulon Targets (GBM-CoRegNet)"])
    
    with tab1:
        st.markdown(f"**Conserved vs. Divergent Regulators (Top {top_n_regs_val})**")
        fig_bar = plot_regulatory_gap_bar(query_vector, best_ccle_vector, top_n_regs=top_n_regs_val, model_label=best_ccle)
        st.pyplot(fig_bar)
        plt.close(fig_bar)
        
    with tab2:
        radar_limit = min(top_n_regs_val, 15)
        st.markdown(f"**Core Master Regulator Alignment (Plotting Top {radar_limit})**")
        top_patient_regs = query_vector.abs().sort_values(ascending=False).head(radar_limit).index.tolist()
        try:
            fig_radar = plot_regulatory_radar(query_vector, best_ccle_vector, reg_subset=top_patient_regs, model_label=best_ccle)
            st.pyplot(fig_radar)
            plt.close(fig_radar)
        except Exception as e:
            st.error(f"Not enough common regulators for radar plot: {e}")

    with tab3:
        net_edges = load_network_edges(NETWORK_EDGES_PATH)
        ev_local = evidence_table(query_vector, best_ccle_vector)
        ev_local["Abs_Patient"] = ev_local["Patient_Influence"].abs()
        ev_local["Abs_Diff"] = (ev_local["Model_Influence"] - ev_local["Patient_Influence"]).abs()
        reg_options = (
            ev_local.sort_values("Abs_Patient", ascending=False).index.tolist()
            if not ev_local.empty
            else sorted(net_edges["regulator"].unique().tolist())
        )
        chosen_tf = st.selectbox(
            "Inspect GBM-CoRegNet target regulon:",
            options=reg_options,
            index=0,
            help="Sorted by patient regulator salience |p_r|; view network-annotated activated (+) and repressed (-) targets.",
        )
        if chosen_tf in ev_local.index:
            r_p = float(ev_local.loc[chosen_tf, "Patient_Influence"])
            r_m = float(ev_local.loc[chosen_tf, "Model_Influence"])
            mc1, mc2, mc3 = st.columns(3)
            mc1.metric("Patient Influence (Z)", f"{r_p:+.2f}")
            mc2.metric(f"{best_ccle} Influence (Z)", f"{r_m:+.2f}")
            mc3.metric("Model − Patient Δ", f"{(r_m - r_p):+.2f}")
        tf_sub = net_edges[net_edges["regulator"] == chosen_tf]
        pos_targets = sorted(tf_sub.loc[tf_sub["sign"] == 1, "target"].tolist())
        neg_targets = sorted(tf_sub.loc[tf_sub["sign"] == -1, "target"].tolist())
        tc1, tc2 = st.columns(2)
        with tc1:
            st.markdown(f"**Activated Targets (+1, n={len(pos_targets)})**")
            st.caption(", ".join(pos_targets[:60]) + (" ..." if len(pos_targets) > 60 else "") if pos_targets else "None")
        with tc2:
            st.markdown(f"**Repressed Targets (−1, n={len(neg_targets)})**")
            st.caption(", ".join(neg_targets[:60]) + (" ..." if len(neg_targets) > 60 else "") if neg_targets else "None")
        st.caption("Influence scores summarize coordinated target-gene transcription in GBM-CoRegNet rather than directly measured protein activity.")

if show_all_models:
    with st.expander("All eligible models"):
        all_scores = ranked_full.join(public_model_metadata(reference_meta))
        if show_knn:
            all_scores = all_scores.join(model_neighborhoods)
        if show_sensitivity and sensitivity is not None:
            all_scores = all_scores.join(sensitivity)
        st.dataframe(all_scores, use_container_width=True)
        st.download_button("Download all eligible models", all_scores.to_csv(), file_name="RegMatch_All_Eligible_Models.csv")

# Optional global 2D UMAP atlas view (computed lazily on opt-in, complementing patient-centered views).
with st.expander("🗺️ Optional Global 2D UMAP Atlas View (Non-Ranking Context)", expanded=False):
    st.info(
        f"Context-only visualization on all {len(patient_data.index)} regulators using {umap_metric} distance. "
        f"Model ranking strictly uses high-dimensional {ras_metric} over {len(active_regulators)} regulators; "
        "2D projection proximity does not govern Top-K order."
    )
    render_umap = st.checkbox(
        "Compute & render 2D UMAP projection (runs 1,612-patient UMAP fit on first toggle)",
        value=False,
    )
    if render_umap:
        u_col1, u_col2, u_col3 = st.columns([0.4, 2.2, 0.4])
        with u_col2:
            try:
                fig_umap = get_cached_umap(
                    patient_data, ccle_data_filtered, query_vector,
                    user_query, top_ccle_list,
                    validator.patient_metadata, validator.ccle_subtypes,
                    selected_schema, umap_metric, public_model_metadata(reference_meta),
                    show_all_models=show_all_models, model_neighborhoods=model_neighborhoods,
                    highlighted_patient_ids=inspected_neighbors.index.tolist() if inspected_neighbors is not None else None,
                    inspected_model=inspected_model
                )
                st.pyplot(fig_umap)
                plt.close(fig_umap)
                st.caption("Patient + Top-K models" if not show_all_models else "Patient + Top-K recommendations + all other eligible models")
            except Exception as e:
                st.error(f"Failed to generate UMAP: {e}")

if inspected_neighbors is not None:
    with st.expander(f"Nearest {len(inspected_neighbors)} reference patients for inspected model `{inspected_model}`", expanded=True):
        st.write(inspected_neighbors.Patient_Class.value_counts().rename("Patient count").to_dict())
        st.dataframe(inspected_neighbors, use_container_width=True)
        st.download_button(
            "Download inspected patient neighbors",
            inspected_neighbors.to_csv(),
            file_name=f"RegMatch_{inspected_model}_patient_neighbors.csv",
        )

# Supplemental tables retain complete reliability metrics and regulator evidence.
with st.expander("Recommendation reliability and complete regulatory evidence"):
    coverage = len(query_vector.index.intersection(ccle_data.index)) / len(patient_data.index)
    st.write(f"Measured regulator coverage: {coverage:.1%}. Ranking is computed in influence space, not from 2D UMAP distances.")
    neighbors = compute_ras(query_vector, patient_data.drop(columns=[user_query], errors='ignore'), method='pearson').nlargest(10)
    st.dataframe(neighbors.rename('Atlas_Correlation').to_frame().join(validator.patient_metadata), use_container_width=True)
    full_evidence = evidence_table(query_vector, best_ccle_vector)
    st.dataframe(full_evidence, use_container_width=True)
    st.download_button("Download complete regulatory evidence", full_evidence.to_csv(),
                       file_name=f"RegMatch_Evidence_{user_query}_{best_ccle}.csv")
    st.caption("A discrepancy alone does not establish culture-induced drift. Reference support and stability are descriptive, not calibrated OOD or correctness probabilities.")
