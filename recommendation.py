"""Class-aware recommendation using stored published influence profiles.

No expression score, new gene-rank transform, or 2D distance enters the ranking.
"""

import numpy as np
import pandas as pd
from core import compute_ras, recommend_cell_lines, ranking_stability


def recommend_models(
    query,
    models,
    metadata,
    top_k=5,
    method="ccc",
    query_class=None,
    same_class=False,
    model_types=None,
    min_coverage=0.9,
):
    if not models.columns.isin(metadata.index).all():
        raise ValueError("Every model requires provenance/class metadata.")
    coverage = len(query.index.intersection(models.index)) / len(models.index)
    if coverage < min_coverage:
        raise ValueError(
            f"Regulator coverage {coverage:.1%} is below {min_coverage:.0%}."
        )
    ids = models.columns
    if model_types is not None:
        ids = ids[metadata.loc[ids, "Model_Type"].isin(model_types)]
    if same_class:
        if query_class is None or pd.isna(query_class) or query_class == "Unknown":
            raise ValueError(
                "Same-class search requires a supplied or stored query class."
            )
        ids = ids[metadata.loc[ids, "cRegMap.k7"].eq(query_class)]
    if len(ids) == 0:
        raise ValueError(
            "No eligible models satisfy these filters. Broaden the search explicitly."
        )
    ranked = recommend_cell_lines(query, models[ids], top_k=top_k, method=method)
    ranked = ranked.join(metadata)
    ranked["Class_Agreement"] = (
        "Unknown"
        if query_class is None or pd.isna(query_class) or query_class == "Unknown"
        else ranked["cRegMap.k7"]
        .eq(query_class)
        .map({True: "Same", False: "Different"})
    )
    ranked["Regulator_Coverage"] = coverage
    return ranked, models[ids]


def atlas_support(query, atlas, exclude_id=None, neighbors=10):
    ids = (
        atlas.columns.drop(exclude_id, errors="ignore")
        if exclude_id is not None
        else atlas.columns
    )
    scores = (
        compute_ras(query, atlas[ids], method="pearson").dropna().nlargest(neighbors)
    )
    return scores.rename("Atlas_Correlation")


def discrepancy_table(query, model):
    common = query.index.intersection(model.index)
    out = pd.DataFrame(
        {"Patient_Influence": query.loc[common], "Model_Influence": model.loc[common]}
    )
    if not np.isfinite(out.to_numpy()).all():
        raise ValueError("Nonfinite evidence values")
    out["Absolute_Discrepancy"] = (out.Patient_Influence - out.Model_Influence).abs()
    out["Same_Sign"] = np.sign(out.Patient_Influence) == np.sign(out.Model_Influence)
    out["Preservation_Display_Score"] = (
        out.Patient_Influence.abs() - 2 * out.Absolute_Discrepancy
    )
    return out.sort_values("Absolute_Discrepancy", ascending=False)


def display_query_coordinate(query, atlas, coordinates, exclude_id=None):
    """Approximate neighbor barycenter for display only, NOT the published projection algorithm."""
    scores = atlas_support(query, atlas, exclude_id, neighbors=10)
    weights = np.maximum(scores.to_numpy(), 0) ** 2
    if weights.sum() == 0:
        raise ValueError(
            "No positively correlated atlas neighbors for display placement."
        )
    return np.average(
        coordinates.loc[scores.index, ["Map1", "Map2"]], axis=0, weights=weights
    )
