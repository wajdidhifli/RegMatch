"""Model annotations and visibility must not change scientific ranking."""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core import recommend_cell_lines
from workflow_extensions import patient_neighborhoods, public_model_metadata, nearest_reference_patients
from visualization import plot_umap_projection


def test_patient_votes_and_metadata_do_not_use_stored_model_assignments():
    q = pd.Series([1., -2., 3., 0.], index=list("abcd"))
    models = pd.DataFrame({"m": q, "other": -q})
    patients = pd.DataFrame({"p1": q, "p2": q * 0.9, "p3": -q})
    labels = pd.DataFrame({"cRegMap.k7": ["PN", "MES", "MES"]}, index=patients.columns)
    before = recommend_cell_lines(q, models)
    one = patient_neighborhoods(models, patients, labels, k=1)
    two = patient_neighborhoods(models, patients, labels, k=2)
    assert one.loc["m", "KNN_Neighborhood"] == "PN"
    assert two.loc["m", "KNN_Neighborhood"] == "Mixed"
    assert two.loc["m", "Neighbor_Support"] == 0.5
    pd.testing.assert_frame_equal(before, recommend_cell_lines(q, models))
    metadata = pd.DataFrame({"Model_Type": ["Cell Line"], "cRegMap.k7": ["MES"],
                             "Verhaak": ["Classical"], "Subtype": ["MES"],
                             "K7_Label_Source": ["published"]}, index=["m"])
    assert list(public_model_metadata(metadata)) == ["Model_Type"]


def test_inspected_neighbors_are_exactly_the_voting_patients():
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    patients = pd.read_csv(root / "patient_influence_full_norm.csv", index_col=0)
    models = pd.read_csv(root / "reference_models_baselines.csv", index_col=0)[["A1207"]]
    labels = pd.read_csv(root / "patient_metadata.csv", index_col=0)
    actual = nearest_reference_patients(models.A1207, patients, labels, k=10)
    annotation = patient_neighborhoods(models, patients, labels, k=10)
    assert actual.Patient_Class.value_counts().to_dict() == {"MES": 7, "PN": 2, "CL-B": 1}
    assert actual.index[0] == "TCGA-08-0392"
    assert actual.Pearson_Similarity.is_monotonic_decreasing
    assert annotation.loc["A1207", "Neighbor_Support"] == 0.7
    assert annotation.loc["A1207", "KNN_Neighborhood"] == "MES"


def test_top_k_visibility_is_neutral_and_does_not_change_projection():
    class Reducer:
        def __init__(self):
            self.inputs = []

        def transform(self, values):
            self.inputs.append(values.copy())
            return np.array([[10., 10.], [20., 20.]])

    patients = pd.DataFrame({"p1": [1., 2., 3.], "p2": [3., 1., 2.]})
    models = pd.DataFrame({"m1": [1., 2., 4.], "m2": [4., 2., 1.]})
    patient_meta = pd.DataFrame({"cRegMap.k7": ["PN", "MES"]}, index=patients.columns)
    stored = pd.DataFrame({"cRegMap.k7": ["PN", "MES"]}, index=models.columns)
    reducer = Reducer()
    figures = []
    for show_all in [False, True]:
        figures.append(plot_umap_projection(patients, models, patients.p1, "p1", ["m1"],
            patient_meta, stored, fitted_reducer=reducer,
            precomputed_p_embedding=np.array([[0., 0.], [1., 1.]]),
            show_all_models=show_all))
    np.testing.assert_array_equal(reducer.inputs[0], reducer.inputs[1])
    for fig, count in zip(figures, [1, 2]):
        markers = [c for c in fig.axes[0].collections
                   if tuple(c.get_offsets()[0]) in [(10., 10.), (20., 20.)]]
        assert len(markers) == count
        for marker in markers:
            np.testing.assert_allclose(marker.get_facecolors()[0, :3], [115 / 255] * 3)
        plt.close(fig)

    fig = plot_umap_projection(patients, models, patients.p1, "p1", ["m1"],
        patient_meta, stored, fitted_reducer=reducer,
        precomputed_p_embedding=np.array([[0., 0.], [1., 1.]]),
        highlighted_patient_ids=["p2"], inspected_model="m1")
    rings = [c for c in fig.axes[0].collections if c.get_facecolors().size == 0]
    assert len(rings) == 2
    np.testing.assert_array_equal(rings[0].get_offsets(), [[1., 1.]])
    np.testing.assert_array_equal(rings[1].get_offsets(), [[10., 10.]])
    np.testing.assert_array_equal(reducer.inputs[0], reducer.inputs[-1])
    plt.close(fig)
