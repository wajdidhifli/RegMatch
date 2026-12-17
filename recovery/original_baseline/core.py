"""
RegMatch Core Module
Computes the Regulatory Affinity Score (RAS) between a query sample and reference cell lines.
"""

import numpy as np
import pandas as pd
from typing import Union, List, Tuple
from scipy.stats import pearsonr

def compute_ras(query_vector: pd.Series, ref_matrix: pd.DataFrame, method: str = 'weighted_cosine', use_all: bool = True, top_n: int = None, per_class: bool = False) -> pd.Series:
    """
    Compute the Regulatory Affinity Score (RAS) between a query sample and a pool of reference cell lines.
    
    Parameters:
    - query_vector: pd.Series of shape (N_regulators,) representing the influence scores of the patient sample.
    - ref_matrix: pd.DataFrame of shape (N_regulators, N_cell_lines) containing baseline influence vectors.
    - method: Metric to use. Options: 'weighted_cosine', 'pearson', 'spearman', 'cosine'.
    - use_all: If True, uses all regulators.
    - top_n: If use_all=False, limits to Top N regulators.
    - per_class: If True and use_all=False, uses Top N positive AND Top N negative regulators.
    
    Returns:
    - pd.Series of shape (N_cell_lines,) with the affinity scores.
    """
    # Ensure indexes are aligned
    common_regs = query_vector.index.intersection(ref_matrix.index)
    
    # Handle Subtype Masking or Top-N logic
    if not use_all:
        if top_n is not None and not per_class:
            subset_regs = query_vector.abs().sort_values(ascending=False).head(top_n).index
        elif top_n is not None and per_class:
            top_pos = query_vector[query_vector > 0].sort_values(ascending=False).head(top_n).index
            top_neg = query_vector[query_vector < 0].sort_values(ascending=True).head(top_n).index
            subset_regs = top_pos.union(top_neg)
        else:
            # If no top_n but use_all is False, we assume external subsetting (Subtype Context)
            subset_regs = common_regs
            
        common_regs = common_regs.intersection(subset_regs)
        
    P = query_vector.loc[common_regs].values
    C = ref_matrix.loc[common_regs].values # Shape: (N_regs, N_cells)
    
    if method == 'weighted_cosine' or method == 'ccc':
        # --- Lin's Concordance Correlation Coefficient (Vectorized) ---
        mean_P = np.mean(P)
        mean_C = np.mean(C, axis=0)
        var_P = np.var(P)
        var_C = np.var(C, axis=0)
        cov = np.mean((P - mean_P)[:, np.newaxis] * (C - mean_C), axis=0)
        scores = (2 * cov) / (var_P + var_C + (mean_P - mean_C)**2 + 1e-9)
        
    elif method == 'pearson':
        # --- Pearson Correlation (Vectorized) ---
        mean_P = np.mean(P)
        mean_C = np.mean(C, axis=0)
        P_diff = P - mean_P
        C_diff = C - mean_C
        norm_P = np.linalg.norm(P_diff)
        norm_C = np.linalg.norm(C_diff, axis=0)
        scores = np.dot(P_diff, C_diff) / (norm_P * norm_C + 1e-9)
        
    elif method == 'cosine':
        numerator = np.dot(P, C)
        den_P = np.linalg.norm(P)
        den_C = np.linalg.norm(C, axis=0)
        scores = numerator / (den_P * den_C + 1e-9)
        
    elif method == 'euclidean':
        # Negative Euclidean distance (closer = higher score)
        # Scaled to roughly match [0, 1] range via exponential kernel
        dists = np.linalg.norm(C - P[:, np.newaxis], axis=0)
        scores = np.exp(-dists / (np.median(dists) + 1e-9))
        
    else:
        raise ValueError(f"Unknown method '{method}'")
        
    # Standardize result series
    return pd.Series(scores, index=ref_matrix.columns, name='Affinity_Score')

def recommend_cell_lines(query_vector: pd.Series, ref_matrix: pd.DataFrame, top_k: int = 5, use_all: bool = True, top_n_regs: int = None, per_class: bool = False, method: str = 'ccc') -> pd.DataFrame:
    """
    Generates a ranked table of the most representative cell lines for a given patient query.
    """
    scores = compute_ras(query_vector, ref_matrix, method=method, use_all=use_all, top_n=top_n_regs, per_class=per_class)
    ranked_df = scores.sort_values(ascending=False).to_frame()
    ranked_df['Rank'] = np.arange(1, len(ranked_df) + 1)
    
    return ranked_df.head(top_k)
def get_subtype_markers(patient_data: pd.DataFrame, patient_metadata: pd.DataFrame, subtype_col: str = "cRegMap.k7", top_n: int = 50) -> dict:
    """
    Calculates the canonical regulatory markers for each GBM subtype within a specific schema.
    """
    signatures = {}
    subtypes = patient_metadata[subtype_col].dropna().unique()
    
    for sub in subtypes:
        # Get patients of this subtype using the specified column
        sub_patients = patient_metadata[patient_metadata[subtype_col] == sub].index
        sub_patients = sub_patients.intersection(patient_data.columns)
        
        if len(sub_patients) == 0: continue
        
        # Calculate mean influence for this subtype vs others
        sub_mean = patient_data[sub_patients].mean(axis=1)
        
        # Markers = top absolute mean influence (strongest drivers/repressors of the class)
        markers = sub_mean.abs().sort_values(ascending=False).head(top_n).index.tolist()
        signatures[sub] = markers
        
    return signatures

def predict_subtype(query_vector: pd.Series, patient_data: pd.DataFrame, patient_metadata: pd.DataFrame, subtype_col: str = "cRegMap.k7") -> str:
    """
    Predicts the subtype of an external sample by finding the closest subtype centroid in a given schema.
    """
    subtypes = patient_metadata[subtype_col].dropna().unique()
    best_sub = "Unknown"
    max_sim = -1
    
    common_regs = query_vector.index.intersection(patient_data.index)
    
    for sub in subtypes:
        sub_patients = patient_metadata[patient_metadata[subtype_col] == sub].index
        sub_patients = sub_patients.intersection(patient_data.columns)
        if len(sub_patients) == 0: continue
        
        centroid = patient_data.loc[common_regs, sub_patients].mean(axis=1)
        sim = pearsonr(query_vector.loc[common_regs], centroid)[0]
        if sim > max_sim:
            max_sim = sim
            best_sub = sub
            
    return best_sub
