"""
RegMatch Visualization Module
Generates plots for the Regulatory Gap Analysis, comparing query samples to their recommended cell lines.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator
from typing import List


_CLASS_PALETTE = {
    'PN': '#33a02c', 'PN-L': '#ff66cc', 'NL': '#00bfff',
    'CL-A': '#c49c00', 'CL-B': '#9999ff', 'CL-C': '#00cc99',
    'MES': '#ff6666', 'Unknown': '#999999',
    'Proneural': '#33a02c', 'Classical': '#c49c00',
    'Mesenchymal': '#ff6666', 'Neural': '#00bfff', 'Mixed': '#999999',
}

_MODEL_MARKERS = {"Cell Line": "s", "PDX": "X", "Organoid": "^", "Patient": "o"}


def _resolve_model_color(name, model_neighborhoods=None):
    """Neutral gray by default; colored only by explicit patient-neighborhood annotation."""
    if model_neighborhoods is None or name not in model_neighborhoods.index:
        return '#737373'
    return _CLASS_PALETTE.get(model_neighborhoods.loc[name, 'KNN_Neighborhood'], '#737373')


def _resolve_model_type(name, reference_meta=None):
    if reference_meta is not None and name in reference_meta.index and "Model_Type" in reference_meta.columns:
        return str(reference_meta.loc[name, "Model_Type"])
    return "Cell Line"


def _add_model_legend(ax, model_neighborhoods=None, include_patient=False, inspected_model=None, title="Models"):
    handles = [
        Line2D([0], [0], marker='s', color='w', label='Cell Line', markerfacecolor='#333333', markersize=8),
        Line2D([0], [0], marker='X', color='w', label='PDX', markerfacecolor='#333333', markersize=8),
        Line2D([0], [0], marker='^', color='w', label='Organoid', markerfacecolor='#333333', markersize=8),
    ]
    if include_patient:
        handles.append(
            Line2D([0], [0], marker='P', color='w', label='Target Patient', markerfacecolor='#f1c40f',
                   markeredgecolor='black', markersize=10)
        )
    if inspected_model is not None:
        handles.append(
            Line2D([0], [0], marker='o', color='w', label=f'Inspected ({inspected_model})',
                   markerfacecolor='none', markeredgecolor='#6a00a8', markeredgewidth=1.8, markersize=9)
        )
    if model_neighborhoods is not None and "KNN_Neighborhood" in model_neighborhoods.columns:
        seen = [c for c in _CLASS_PALETTE if c in set(model_neighborhoods["KNN_Neighborhood"].dropna())]
        for cls_name in seen:
            handles.append(
                Line2D([0], [0], marker='o', color='w', label=f'KNN: {cls_name}',
                       markerfacecolor=_CLASS_PALETTE[cls_name], markersize=7)
            )
    ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.02, 1.0), frameon=True, title=title, fontsize=8.5)


def _deconflict_label_y(y_positions, min_gap):
    """Push vertically close label positions apart while staying centered around originals."""
    if len(y_positions) <= 1:
        return list(y_positions)
    order = np.argsort(y_positions)
    adjusted = np.array(y_positions, dtype=float)[order]
    for _ in range(12):
        moved = False
        for i in range(1, len(adjusted)):
            diff = adjusted[i] - adjusted[i - 1]
            if diff < min_gap:
                shift = 0.5 * (min_gap - diff)
                adjusted[i - 1] -= shift
                adjusted[i] += shift
                moved = True
        if not moved:
            break
    out = np.empty_like(adjusted)
    out[order] = adjusted
    return out.tolist()

def plot_regulatory_gap_bar(query_vector: pd.Series, cell_line_vector: pd.Series, top_n_regs: int = 15, model_label: str = "Selected Model"):
    """
    Plots a dual-sided bar chart showing the "Master Regulators" that match closely
    and those that diverge significantly between the patient and selected model.
    
    Parameters:
    - query_vector: pd.Series of influence scores for the patient.
    - cell_line_vector: pd.Series of influence scores for the matched model.
    - top_n_regs: Number of extremal regulators to visualize.
    - model_label: Display label for the selected preclinical model.
    """
    common_regs = query_vector.index.intersection(cell_line_vector.index)
    P = query_vector.loc[common_regs]
    C = cell_line_vector.loc[common_regs]
    
    # Calculate Regulatory Gap (Absolute difference in influence)
    gap = np.abs(P - C)
    
    # Identify top matches (smallest gap among highest absolute influence)
    # We care about regulators that are highly active/repressed in the PATIENT
    patient_magnitude = np.abs(P)
    
    # Create a DataFrame for easier sorting
    df = pd.DataFrame({'Patient': P, model_label: C, 'Gap': gap, 'Magnitude': patient_magnitude})
    
    # Most Conserved Regulators: High magnitude in patient, very small gap
    # Penalize gap heavily: Score = Magnitude - alpha * Gap
    df['Conservation_Score'] = df['Magnitude'] - 2.0 * df['Gap']
    top_conserved = df.sort_values(by='Conservation_Score', ascending=False).head(top_n_regs)
    
    # Most Divergent Regulators: High gap
    top_divergent = df.sort_values(by='Gap', ascending=False).head(top_n_regs)
    
    # Plotting
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), sharey=False)
    
    # Left Plot: Conserved
    plot_df_cons = top_conserved[['Patient', model_label]].rename_axis('Regulator').reset_index().melt(id_vars='Regulator', var_name='Source', value_name='Influence Score')
    sns.barplot(data=plot_df_cons, y='Regulator', x='Influence Score', hue='Source', ax=axes[0], palette=['#2c3e50', '#3498db'])
    axes[0].set_title(f'Top {top_n_regs} Conserved Regulatory Drivers', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Master Regulators')
    axes[0].set_xlabel('Standardized Influence Score (Z)')
    
    # Right Plot: Divergent
    plot_df_div = top_divergent[['Patient', model_label]].rename_axis('Regulator').reset_index().melt(id_vars='Regulator', var_name='Source', value_name='Influence Score')
    sns.barplot(data=plot_df_div, y='Regulator', x='Influence Score', hue='Source', ax=axes[1], palette=['#2c3e50', '#e74c3c'])
    axes[1].set_title(f'Top {top_n_regs} Divergent Regulators', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('')
    axes[1].set_xlabel('Standardized Influence Score (Z)')
    
    plt.tight_layout()
    return fig

def plot_regulatory_radar(query_vector: pd.Series, cell_line_vector: pd.Series, reg_subset: List[str], model_label: str = "Selected Model"):
    """
    Plots a radar chart for a specific subset of Master Regulators, comparing the patient to the model.
    """
    labels = np.array(reg_subset)
    
    # Ensure subset exists
    valid_labels = [label for label in labels if label in query_vector.index and label in cell_line_vector.index]
    if len(valid_labels) < 3:
        raise ValueError("Need at least 3 valid regulators to plot a radar chart.")
    
    labels = np.array(valid_labels)
    P_vals = query_vector.loc[labels].values
    C_vals = cell_line_vector.loc[labels].values
    
    angle = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
    
    # Close the plot
    P_vals_closed = np.concatenate((P_vals, [P_vals[0]]))
    C_vals_closed = np.concatenate((C_vals, [C_vals[0]]))
    angle_closed = np.concatenate((angle, [angle[0]]))
    
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    
    ax.plot(angle_closed, P_vals_closed, color='#2c3e50', linewidth=2, label='Patient Sample')
    ax.fill(angle_closed, P_vals_closed, color='#2c3e50', alpha=0.25)
    
    ax.plot(angle_closed, C_vals_closed, color='#e74c3c', linewidth=2, linestyle='dashed', label=model_label)
    ax.fill(angle_closed, C_vals_closed, color='#e74c3c', alpha=0.15)
    
    ax.set_thetagrids(angle * 180 / np.pi, labels, fontsize=11)
    ax.set_title('Regulatory Network Fidelity', y=1.08, fontsize=15, fontweight='bold')
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    
    return fig

def plot_umap_projection(
    patient_df: pd.DataFrame, 
    ccle_df: pd.DataFrame, 
    query_vector: pd.Series, 
    query_id: str, 
    top_matches: list, 
    patient_meta: pd.DataFrame, 
    ccle_sub: pd.DataFrame, 
    subtype_col: str = "cRegMap.k7", 
    metric: str = "correlation", 
    reference_meta: pd.DataFrame = None,
    fitted_reducer = None,
    precomputed_p_embedding = None,
    show_all_models: bool = False,
    model_neighborhoods: pd.DataFrame = None,
    highlighted_patient_ids: list = None,
    inspected_model: str = None
):
    """
    Computes and plots a reference-based UMAP projection of the influence space,
    anchored on the human patient metacohort, and projects preclinical models (cell lines, organoids, PDXs)
    and the target patient query onto this invariant reference coordinate system.
    """
    try:
        import umap.umap_ as umap
    except ImportError:
        import umap
        
    # Align features across patient_df, ccle_df, and query_vector
    common_features = patient_df.index
    if ccle_df is not None and not ccle_df.empty:
        common_features = common_features.intersection(ccle_df.index)
    if query_vector is not None:
        common_features = common_features.intersection(query_vector.index)

    p_sub = patient_df.loc[common_features].dropna()
    common_features = p_sub.index
    patient_names = p_sub.columns

    # 1. Fit or reuse the reference manifold strictly on the human patient metacohort
    if fitted_reducer is not None and precomputed_p_embedding is not None:
        reducer = fitted_reducer
        p_embedding = precomputed_p_embedding
    else:
        reducer = umap.UMAP(n_neighbors=15, random_state=42, metric=metric)
        p_embedding = reducer.fit_transform(p_sub.T.values)

    # 2. Project preclinical models onto the invariant reference patient manifold
    if ccle_df is not None and not ccle_df.empty:
        c_sub = ccle_df.loc[common_features].fillna(0)
        c_embedding = reducer.transform(c_sub.T.values)
        model_names = c_sub.columns
    else:
        c_embedding = np.empty((0, 2))
        model_names = pd.Index([])

    # 3. Project target query point
    if query_id in patient_names:
        q_idx = list(patient_names).index(query_id)
        q_coord = p_embedding[q_idx : q_idx + 1]
    else:
        q_vec = query_vector.loc[common_features].fillna(0).values.reshape(1, -1)
        q_coord = reducer.transform(q_vec)

    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    
    palette = {
        'PN': '#33a02c', 'PN-L': '#ff66cc', 'NL': '#00bfff', 
        'CL-A': '#c49c00', 'CL-B': '#9999ff', 'CL-C': '#00cc99', 
        'MES': '#ff6666', 'Unknown': '#999999'
    }
    
    # Patient class palette is independent of any model annotation.
    palette.update({'Proneural': '#33a02c', 'Classical': '#c49c00',
                    'Mesenchymal': '#ff6666', 'Neural': '#00bfff', 'Mixed': '#999999'})
    # Marker map for model types
    marker_map = {"Cell Line": "s", "PDX": "X", "Organoid": "^", "Patient": "o"}
    
    # 1. Plot Patients (Background Reference Atlas) - Vectorized by subtype
    patient_subtypes = np.array([patient_meta.loc[name, subtype_col] if name in patient_meta.index else 'Unknown' for name in patient_names])
    is_query = np.array([name == query_id for name in patient_names])
    
    for sub, color in palette.items():
        mask = (patient_subtypes == sub) & (~is_query)
        if np.any(mask):
            ax.scatter(p_embedding[mask, 0], p_embedding[mask, 1], c=color, marker='o', s=16, alpha=0.35, zorder=1)

    # Highlight neighbors computed in influence space, not nearest points in 2D.
    highlighted = np.isin(patient_names, highlighted_patient_ids or [])
    if np.any(highlighted):
        ax.scatter(p_embedding[highlighted, 0], p_embedding[highlighted, 1],
                   facecolors='none', edgecolors='black', marker='o', s=85,
                   linewidths=1.3, zorder=6)

    # Always transform the same eligible pool above; visibility never changes projection.
    if len(model_names) > 0:
        model_types = np.array([reference_meta.loc[name, "Model_Type"] if (reference_meta is not None and name in reference_meta.index) else 'Cell Line' for name in model_names])
        is_top = np.isin(model_names, top_matches)
        def model_color(name):
            if model_neighborhoods is None or name not in model_neighborhoods.index:
                return '#737373'
            return palette.get(model_neighborhoods.loc[name, 'KNN_Neighborhood'], '#737373')
        if show_all_models:
            for idx in np.where(~is_top)[0]:
                ax.scatter(c_embedding[idx, 0], c_embedding[idx, 1],
                           c=model_color(model_names[idx]), marker=marker_map.get(model_types[idx], 's'),
                           s=35, alpha=0.5, zorder=2)
        for idx in np.where(is_top)[0]:
            name = model_names[idx]
            ax.scatter(c_embedding[idx, 0], c_embedding[idx, 1], c=model_color(name),
                       marker=marker_map.get(model_types[idx], 's'), s=130,
                       edgecolors='black', linewidth=1.8, zorder=4)
            ax.annotate(name, (c_embedding[idx, 0] + 0.12, c_embedding[idx, 1] + 0.12),
                        fontsize=8.5, weight='bold', zorder=5)
        if inspected_model in model_names:
            idx = model_names.get_loc(inspected_model)
            ax.scatter(c_embedding[idx, 0], c_embedding[idx, 1],
                       facecolors='none', edgecolors='#6a00a8', marker=marker_map.get(model_types[idx], 's'),
                       s=240, linewidths=2, zorder=7)
            if inspected_model not in top_matches:
                ax.annotate(inspected_model, c_embedding[idx] + 0.12, fontsize=8.5, zorder=8)

    # 3. Plot Query Point
    ax.scatter(q_coord[0, 0], q_coord[0, 1], c="#f1c40f", marker='P', s=230, edgecolors='black', linewidth=2.2, zorder=10, label="Target Query")

    ax.set_title(f"Regulatory Reference Map ({len(common_features)} TFs, {metric})", fontsize=14, fontweight='bold')
    ax.set_xlabel("UMAP 1 (Patient Coordinate Frame)")
    ax.set_ylabel("UMAP 2 (Patient Coordinate Frame)")
    
    # 4. Construct Dual Legend (Subtypes and Model Types)
    from matplotlib.lines import Line2D
    
    # --- Legend 1: Molecular Subtypes (Colors) ---
    subtype_elements = [
        Line2D([0], [0], marker='s', color='w', label=k, markerfacecolor=v, markersize=10)
        for k, v in palette.items() if k in set(patient_subtypes)
    ]
    leg1 = ax.legend(handles=subtype_elements, loc='upper left', title="Patient Classes", bbox_to_anchor=(1, 1))
    ax.add_artist(leg1)
    
    # --- Legend 2: Model Archetypes (Shapes) ---
    model_elements = [
        Line2D([0], [0], marker='s', color='w', label='Cell Line', markerfacecolor='#333333', markersize=10),
        Line2D([0], [0], marker='X', color='w', label='PDX', markerfacecolor='#333333', markersize=10),
        Line2D([0], [0], marker='^', color='w', label='Organoid', markerfacecolor='#333333', markersize=10),
        Line2D([0], [0], marker='P', color='w', label='Target Patient', markerfacecolor='#f1c40f', markersize=12)
    ]
    if np.any(highlighted):
        model_elements.append(Line2D([0], [0], marker='o', color='w',
            label='Actual KNN patients', markerfacecolor='none', markeredgecolor='black', markersize=9))
    if inspected_model is not None:
        model_elements.append(Line2D([0], [0], marker='s', color='w',
            label='Inspected model', markerfacecolor='none', markeredgecolor='#6a00a8', markersize=10))
    ax.legend(handles=model_elements, loc='lower left', title="Model Shapes", bbox_to_anchor=(1, 0))
    
    plt.tight_layout()
    return fig


def _semantic_angles(query_vector, models_df, model_names):
    """Deterministic angular layout from 2D PCA of candidate models around query."""
    n_models = len(model_names)
    if n_models == 0:
        return np.array([])
    if n_models < 3 or query_vector is None:
        return np.linspace(0.0, 2.0 * np.pi, n_models, endpoint=False)
    common = query_vector.index.intersection(models_df.index)
    if len(common) < 2:
        return np.linspace(0.0, 2.0 * np.pi, n_models, endpoint=False)
    mat = models_df.loc[common, model_names].to_numpy(dtype=float).T
    centered = mat - mat.mean(axis=0, keepdims=True)
    if np.allclose(centered, 0.0):
        return np.linspace(0.0, 2.0 * np.pi, n_models, endpoint=False)
    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    coords = u[:, :min(2, u.shape[1])] * s[:min(2, len(s))]
    if coords.shape[1] < 2 or s[1] <= 1e-10:
        return np.linspace(0.0, 2.0 * np.pi, n_models, endpoint=False)
    # Deterministic sign convention: largest magnitude element of each column positive.
    for col in range(2):
        idx_max = int(np.argmax(np.abs(coords[:, col])))
        if coords[idx_max, col] < 0:
            coords[:, col] *= -1.0
    angles = np.arctan2(coords[:, 1], coords[:, 0])
    # Break exact angular collisions slightly for readable scatter display.
    if n_models > 1:
        order = np.argsort(angles)
        sorted_ang = angles[order].copy()
        min_ang_gap = 0.06
        for i in range(1, n_models):
            if sorted_ang[i] - sorted_ang[i - 1] < min_ang_gap:
                sorted_ang[i] = sorted_ang[i - 1] + min_ang_gap
        angles[order] = sorted_ang
    return angles


def plot_bullseye_target(
    query_vector: pd.Series,
    models_df: pd.DataFrame,
    scores: pd.Series,
    top_matches: list,
    reference_meta: pd.DataFrame = None,
    metric_name: str = "ccc",
    model_neighborhoods: pd.DataFrame = None,
    show_all_models: bool = True,
    inspected_model: str = None,
    query_id: str = "Query",
):
    """Plot a similarity-based radial representation centered on the patient query.

    Radial distance from (0, 0) is strictly an affine function of (-score), guaranteeing
    that higher-ranked models are always visually closer to the patient target.
    """
    ordered_scores = scores.reindex(models_df.columns).dropna().astype(float).sort_values(ascending=False, kind="stable")
    if ordered_scores.empty:
        raise ValueError("No valid finite scores available for target plot.")

    model_names = ordered_scores.index
    vals = ordered_scores.to_numpy()
    s_max, s_min = float(vals[0]), float(vals[-1])
    span = max(s_max - s_min, 0.05)
    s_ceil = s_max + 0.16 * span
    s_floor = s_min - 0.08 * span
    denom = max(s_ceil - s_floor, 1e-9)
    radii = (s_ceil - vals) / denom

    angles = _semantic_angles(query_vector, models_df, model_names)
    xs = radii * np.cos(angles)
    ys = radii * np.sin(angles)

    fig, ax = plt.subplots(figsize=(8.2, 6.4))

    # Concentric score grid rings directly labeled with exact Affinity Scores.
    locator = MaxNLocator(nbins=5)
    ring_scores = [t for t in locator.tick_values(s_min, s_max) if s_min - 0.02 * span <= t <= s_max + 0.04 * span]
    if not ring_scores:
        ring_scores = [s_max, 0.5 * (s_max + s_min), s_min]
    for tick_val in ring_scores:
        r_ring = (s_ceil - tick_val) / denom
        if 0.08 <= r_ring <= 1.05:
            ax.add_patch(Circle((0, 0), r_ring, fill=False, linestyle="--", linewidth=0.9, edgecolor="#cbd5e1", zorder=0))
            ax.text(r_ring * np.cos(np.deg2rad(58)), r_ring * np.sin(np.deg2rad(58)),
                    f"{tick_val:.2f}", fontsize=8, color="#475569", ha="left", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.8), zorder=1)

    top_set = set(top_matches)
    top_in_pool = [m for m in top_matches if m in ordered_scores.index]
    if top_in_pool and len(top_in_pool) < len(ordered_scores):
        cutoff_score = float(ordered_scores.loc[top_in_pool].min())
        cutoff_r = (s_ceil - cutoff_score) / denom
        ax.add_patch(Circle((0, 0), cutoff_r, fill=False, linestyle=":", linewidth=1.4, edgecolor="#1f5a8a", alpha=0.85, zorder=1))

    is_top = np.isin(model_names, top_matches)
    if show_all_models:
        for idx in np.where(~is_top)[0]:
            name = model_names[idx]
            color = _resolve_model_color(name, model_neighborhoods)
            ax.scatter(xs[idx], ys[idx], c=color, marker=_MODEL_MARKERS.get(_resolve_model_type(name, reference_meta), "s"),
                       s=44, alpha=0.55, zorder=2)

    # Subtle radial guide spokes + rank annotations for Top-K models.
    label_candidates = []
    for idx in np.where(is_top)[0]:
        name = model_names[idx]
        rank_num = top_matches.index(name) + 1 if name in top_matches else int(idx + 1)
        color = "#1f5a8a" if model_neighborhoods is None else _resolve_model_color(name, model_neighborhoods)
        ax.plot([0.0, xs[idx]], [0.0, ys[idx]], color="#94a3b8", linewidth=0.8, alpha=0.5, zorder=1.5)
        ax.scatter(xs[idx], ys[idx], c=color, marker=_MODEL_MARKERS.get(_resolve_model_type(name, reference_meta), "s"),
                   s=135, edgecolors="black", linewidths=1.7, zorder=4)
        label_candidates.append((idx, f"#{rank_num} {name} ({vals[idx]:.3f})"))

    # Separate Top-K annotations on left vs right hemispheres to avoid text overlap.
    for side in (-1, 1):
        side_items = [(idx, txt) for idx, txt in label_candidates if (1 if xs[idx] >= 0 else -1) == side]
        if not side_items:
            continue
        raw_ys = [ys[idx] for idx, _ in side_items]
        adj_ys = _deconflict_label_y(raw_ys, min_gap=0.14)
        for (idx, txt), y_adj in zip(side_items, adj_ys):
            x_off = xs[idx] + side * 0.08
            ax.annotate(
                txt,
                xy=(xs[idx], ys[idx]),
                xytext=(x_off, y_adj),
                ha="left" if side > 0 else "right",
                va="center",
                fontsize=8.5,
                weight="bold",
                color="#0f172a",
                arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.8, shrinkA=0, shrinkB=4),
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#e2e8f0", alpha=0.9),
                zorder=6,
            )

    if inspected_model is not None and inspected_model in ordered_scores.index:
        idx = list(model_names).index(inspected_model)
        ax.scatter(xs[idx], ys[idx], facecolors="none", edgecolors="#6a00a8",
                   marker=_MODEL_MARKERS.get(_resolve_model_type(inspected_model, reference_meta), "s"),
                   s=240, linewidths=2.0, zorder=7)

    # Target Query at exact center (0, 0).
    ax.scatter(0.0, 0.0, c="#f1c40f", marker="P", s=240, edgecolors="black", linewidths=2.0, zorder=10)
    ax.annotate(f"Patient\n{query_id}", xy=(0.0, 0.0), xytext=(0.0, -0.09), ha="center", va="top",
                fontsize=8, weight="bold", color="#1e293b", zorder=10)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-1.28, 1.28)
    ax.set_ylim(-1.18, 1.18)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#e2e8f0")
    ax.set_title(f"Similarity-Based Radial Plot ({metric_name}, Patient at Center)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Radial Distance Strictly = Linear Dissimilarity (Inner = Higher Affinity) · Angle = Regulatory Sector", fontsize=9, color="#475569")
    _add_model_legend(ax, model_neighborhoods=model_neighborhoods, include_patient=True, inspected_model=inspected_model)
    plt.tight_layout()
    return fig


def plot_candidate_waterfall(
    scores: pd.Series,
    top_matches: list,
    reference_meta: pd.DataFrame = None,
    metric_name: str = "ccc",
    sensitivity_df: pd.DataFrame = None,
    model_neighborhoods: pd.DataFrame = None,
    inspected_model: str = None,
    query_id: str = "Query",
    max_rows: int = 45,
):
    """Plot candidate Affinity Scores in strict rank order with Top-K cutoff and margin callouts."""
    ordered = scores.dropna().astype(float).sort_values(ascending=False, kind="stable")
    if ordered.empty:
        raise ValueError("No valid scores available for candidate waterfall plot.")

    n_total = len(ordered)
    display_all = n_total <= max_rows
    display_scores = ordered if display_all else ordered.head(25)

    if display_all:
        fig, ax = plt.subplots(figsize=(8.5, max(5.8, 0.21 * len(display_scores) + 1.5)))
        curve_ax = None
    else:
        fig, (ax, curve_ax) = plt.subplots(1, 2, figsize=(11.5, 6.8), gridspec_kw={"width_ratios": [1.5, 1.0]})

    names = display_scores.index.tolist()
    vals = display_scores.to_numpy()
    y_pos = np.arange(len(names))
    top_set = set(top_matches)

    ax.axvline(0.0, color="#94a3b8", linewidth=1.0, zorder=0)
    span = max(float(vals.max() - vals.min()), 0.05)

    for i, (name, val) in enumerate(zip(names, vals)):
        is_top = name in top_set
        if model_neighborhoods is not None and name in model_neighborhoods.index:
            color = _resolve_model_color(name, model_neighborhoods)
        else:
            color = "#1f5a8a" if is_top else "#94a3b8"
        lw = 2.2 if is_top else 1.1
        alpha = 0.95 if is_top else 0.65
        ax.hlines(y=i, xmin=min(0.0, val), xmax=max(0.0, val), color=color, linewidth=lw, alpha=alpha, zorder=2)
        ax.scatter(val, i, c=color, marker=_MODEL_MARKERS.get(_resolve_model_type(name, reference_meta), "s"),
                   s=72 if is_top else 36, edgecolors="black" if is_top else "none", linewidths=1.1, zorder=4)
        if inspected_model is not None and name == inspected_model:
            ax.scatter(val, i, facecolors="none", edgecolors="#6a00a8", marker="o", s=140, linewidths=1.8, zorder=5)
        if is_top:
            stab_txt = ""
            if sensitivity_df is not None and name in sensitivity_df.index and "Top1_Stability" in sensitivity_df.columns:
                stab_txt = f" · stab {sensitivity_df.loc[name, 'Top1_Stability']:.0%}"
            offset = 0.025 * span if val >= 0 else -0.025 * span
            ax.text(val + offset, i, f"{val:.3f}{stab_txt}", va="center", ha="left" if val >= 0 else "right",
                    fontsize=8, fontweight="bold", color="#0f172a")

    # Top-K boundary separator & margin annotation (placed below cutoff line to avoid Top-K text overlap).
    x_right = float(vals.max()) + 0.34 * span
    ax.set_xlim(min(float(vals.min()) - 0.14 * span, -0.04), x_right)
    top_indices = [i for i, n in enumerate(names) if n in top_set]
    if top_indices and max(top_indices) + 1 < len(ordered):
        k_boundary = max(top_indices)
        boundary_y = k_boundary + 0.5
        ax.axhline(boundary_y, color="#dc2626", linestyle="--", linewidth=1.2, alpha=0.85, zorder=3)
        boundary_gap = float(ordered.iloc[k_boundary] - ordered.iloc[k_boundary + 1])
        ax.text(x_right - 0.02 * span, boundary_y + 0.18, f"Top-{len(top_indices)} cutoff (Δ={boundary_gap:.3f})",
                fontsize=8, color="#dc2626", ha="right", va="top",
                bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#fecaca", alpha=0.92), zorder=6)

    y_labels = [f"#{i + 1} {n}" for i, n in enumerate(names)]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=8 if len(names) > 20 else 9)
    for tick_label, name in zip(ax.get_yticklabels(), names):
        if name in top_set:
            tick_label.set_fontweight("bold")
            tick_label.set_color("#0f172a")
        else:
            tick_label.set_color("#475569")
    ax.invert_yaxis()
    ax.set_xlabel(f"Affinity Score ({metric_name})", fontsize=10)
    lead_gap = float(ordered.iloc[0] - ordered.iloc[1]) if n_total >= 2 else 0.0
    ax.set_title(f"Candidate Ranking & Score Margin — {query_id}\nTop-1 Lead Δ₁₋₂ = {lead_gap:.3f} (N = {n_total} eligible models)",
                 fontsize=12, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.45)

    if curve_ax is not None:
        ranks = np.arange(1, n_total + 1)
        all_vals = ordered.to_numpy()
        curve_ax.plot(ranks, all_vals, color="#475569", linewidth=1.8)
        curve_ax.axhline(0.0, color="#94a3b8", linewidth=0.9, linestyle=":")
        k_len = len(top_indices)
        if k_len > 0:
            curve_ax.scatter(ranks[:k_len], all_vals[:k_len], color="#1f5a8a", s=45, zorder=4, label=f"Top-{k_len}")
        curve_ax.set_xlabel("Candidate Rank", fontsize=10)
        curve_ax.set_ylabel(f"Affinity Score ({metric_name})", fontsize=10)
        curve_ax.set_title(f"Full Pool Distribution (N={n_total})", fontsize=11, fontweight="bold")
        curve_ax.spines["top"].set_visible(False)
        curve_ax.spines["right"].set_visible(False)
        curve_ax.grid(True, linestyle=":", alpha=0.45)
        curve_ax.legend(frameon=True, fontsize=8.5)

    plt.tight_layout()
    return fig


def plot_ccc_decomposition(
    decomp_df: pd.DataFrame,
    top_matches: list,
    reference_meta: pd.DataFrame = None,
    model_neighborhoods: pd.DataFrame = None,
    inspected_model: str = None,
    query_id: str = "Query",
):
    """Plot Lin's CCC decomposition: Pattern Correlation (rho) vs Scale/Location Fidelity (Cb)."""
    required = {"CCC", "Pearson_r", "Location_Scale_Cb", "SD_Ratio"}
    if decomp_df.empty or not required.issubset(decomp_df.columns):
        raise ValueError("decomp_df must include CCC, Pearson_r, Location_Scale_Cb, and SD_Ratio.")

    fig, ax = plt.subplots(figsize=(8.4, 6.0))
    names = decomp_df.index.tolist()
    rho = decomp_df["Pearson_r"].to_numpy(dtype=float)
    cb = decomp_df["Location_Scale_Cb"].to_numpy(dtype=float)
    ccc_vals = decomp_df["CCC"].to_numpy(dtype=float)

    x_min = min(-0.08, float(rho.min()) - 0.06)
    x_max_data = max(0.32, float(rho.max()) + 0.08)
    y_min = max(0.0, float(cb.min()) - 0.08)
    y_max = min(1.03, float(cb.max()) + 0.08)

    is_top = np.isin(names, top_matches)
    top_indices_all = np.where(is_top)[0]
    top_items = []
    for idx in top_indices_all:
        name = names[idx]
        rank_num = top_matches.index(name) + 1 if name in top_matches else int(idx + 1)
        top_items.append((idx, rank_num, f"#{rank_num} {name} (CCC={ccc_vals[idx]:.3f})"))

    x_right = x_max_data
    adj_y = []
    if top_items:
        label_x = float(max(rho[idx] for idx, _, _ in top_items)) + 0.055 * (x_max_data - x_min)
        adj_y = _deconflict_label_y([cb[idx] for idx, _, _ in top_items], min_gap=max(0.055, 0.085 * (y_max - y_min)))
        x_right = max(x_max_data, label_x + 0.34 * (x_max_data - x_min))
        y_min = min(y_min, min(adj_y) - 0.04)
        y_max = max(y_max, max(adj_y) + 0.04)

    # Iso-CCC curves spanning the entire final plot bounds: CCC = rho * Cb.
    xg, yg = np.meshgrid(np.linspace(x_min, x_right, 260), np.linspace(max(y_min, 0.05), y_max, 200))
    zg = xg * yg
    levels = [lvl for lvl in [-0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6] if zg.min() <= lvl <= zg.max()]
    if levels:
        contours = ax.contour(xg, yg, zg, levels=levels, colors="#cbd5e1", linestyles="--", linewidths=0.9, zorder=0)
        ax.clabel(contours, fmt="CCC=%.1f", fontsize=7.5, colors="#64748b", inline=True)

    ax.axvline(0.0, color="#94a3b8", linewidth=0.9, zorder=0)

    for idx in np.where(~is_top)[0]:
        name = names[idx]
        color = "#737373" if model_neighborhoods is None else _resolve_model_color(name, model_neighborhoods)
        ax.scatter(rho[idx], cb[idx], c=color, marker=_MODEL_MARKERS.get(_resolve_model_type(name, reference_meta), "s"),
                   s=45, alpha=0.58, zorder=2)

    for (idx, _, txt), y_adj in zip(top_items, adj_y):
        name = names[idx]
        color = "#1f5a8a" if model_neighborhoods is None else _resolve_model_color(name, model_neighborhoods)
        ax.scatter(rho[idx], cb[idx], c=color, marker=_MODEL_MARKERS.get(_resolve_model_type(name, reference_meta), "s"),
                   s=130, edgecolors="black", linewidths=1.6, zorder=4)
        ax.annotate(
            txt,
            xy=(rho[idx], cb[idx]),
            xytext=(label_x, y_adj),
            ha="left",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color="#0f172a",
            arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.85, shrinkA=0, shrinkB=5),
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#cbd5e1", alpha=0.92),
            zorder=6,
        )

    if inspected_model is not None and inspected_model in decomp_df.index:
        idx = names.index(inspected_model)
        ax.scatter(rho[idx], cb[idx], facecolors="none", edgecolors="#6a00a8",
                   marker=_MODEL_MARKERS.get(_resolve_model_type(inspected_model, reference_meta), "s"),
                   s=230, linewidths=2.0, zorder=7)

    med_sd = float(decomp_df["SD_Ratio"].median())
    med_cb = float(decomp_df["Location_Scale_Cb"].median())
    ax.text(0.02, 0.03,
            f"Median Model/Patient SD Ratio: {med_sd:.2f}x\nMedian Scale Agreement Cb: {med_cb:.3f}",
            transform=ax.transAxes, fontsize=8.5, va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"))

    ax.set_xlim(x_min, x_right)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Pattern Correlation (Pearson ρ) — Wiring Agreement", fontsize=10)
    ax.set_ylabel("Scale & Offset Fidelity (Cb ∈ [0, 1]) — Amplitude Match", fontsize=10)
    ax.set_title(f"CCC Geometric Decomposition (CCC = ρ × Cb) — {query_id}", fontsize=13, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _add_model_legend(ax, model_neighborhoods=model_neighborhoods, include_patient=False, inspected_model=inspected_model)
    plt.tight_layout()
    return fig

