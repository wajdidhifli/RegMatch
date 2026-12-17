"""Check tie handling and donor alignment with independently calculable examples."""
import pandas as pd
import pytest

from scientific.retrieval_metrics import donor_outcomes, donor_permutation, paired_mrr_difference


def test_midrank_and_fractional_recall_after_gallery_reordering():
    scores = pd.DataFrame([[2, 2, 0], [3, 2, 1], [1, 0, 4]],
                          index=["a", "b", "c"], columns=["a", "b", "c"])
    result = donor_outcomes(scores[["c", "a", "b"]])
    assert result["rank"].tolist() == [1.5, 2.0, 1.0]
    assert result["recall_at_1"].tolist() == [0.5, 0.0, 1.0]
    assert result["recall_at_3"].tolist() == [1.0, 1.0, 1.0]
    assert donor_permutation(scores, count=25) == donor_permutation(scores[["c", "a", "b"]], count=25)


def test_paired_contrast_aligns_by_donor_and_rejects_mismatches():
    observed = pd.Series([1, 0.5], index=["a", "b"])
    baseline = pd.Series([0.25, 0.75], index=["b", "a"])
    assert paired_mrr_difference(observed, baseline, resamples=50) == {
        "delta_mrr": 0.25, "ci_low": 0.25, "ci_high": 0.25}
    with pytest.raises(ValueError):
        paired_mrr_difference(observed, baseline.rename(index={"b": "c"}))
