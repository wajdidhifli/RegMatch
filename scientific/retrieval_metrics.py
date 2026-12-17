"""Prespecified endpoints for one verified tumor and organoid per donor."""
import numpy as np
import pandas as pd


def donor_outcomes(scores: pd.DataFrame) -> pd.DataFrame:
    """Summarize a donor-keyed score matrix with larger scores indicating closer matches."""
    if (len(scores) < 2 or not scores.index.is_unique or not scores.columns.is_unique
            or set(scores.index) != set(scores.columns)):
        raise ValueError("Expected identical unique donor IDs for queries and gallery")
    values = scores.loc[:, scores.index].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Scores must be finite")
    truth = values.diagonal()[:, None]
    above = (values > truth).sum(axis=1)
    tied = (values == truth).sum(axis=1)
    rank = above + (tied + 1) / 2
    return pd.DataFrame({
        "rank": rank, "reciprocal_rank": 1 / rank,
        "recall_at_1": np.clip(1 - above, 0, tied) / tied,
        "recall_at_3": np.clip(3 - above, 0, tied) / tied,
        "normalized_rank": (rank - 1) / (len(scores) - 1),
    }, index=scores.index)


def paired_mrr_difference(method: pd.Series, baseline: pd.Series,
                          *, seed=20261115, resamples=10000) -> dict:
    if (len(method) < 2 or not method.index.is_unique or not baseline.index.is_unique
            or set(method.index) != set(baseline.index)):
        raise ValueError("Expected paired unique donor outcomes")
    delta = (method - baseline.reindex(method.index)).to_numpy(dtype=float)
    if not np.isfinite(delta).all() or resamples < 1:
        raise ValueError("Invalid paired outcomes or bootstrap count")
    rng = np.random.default_rng(seed)
    bootstrap = delta[rng.integers(len(delta), size=(resamples, len(delta)))].mean(axis=1)
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    return {"delta_mrr": float(delta.mean()), "ci_low": float(low), "ci_high": float(high)}


def donor_permutation(scores: pd.DataFrame, *, seed=20261115, count=10000) -> dict:
    observed = donor_outcomes(scores).reciprocal_rank.mean()
    if count < 1:
        raise ValueError("Permutation count must be positive")
    reciprocal = 1 / scores.loc[:, scores.index].rank(axis=1, ascending=False).to_numpy()
    donors = np.arange(len(scores))
    rng = np.random.default_rng(seed)
    null = np.array([reciprocal[donors, rng.permutation(donors)].mean() for _ in range(count)])
    return {"observed_mrr": float(observed), "permutation_mean_mrr": float(null.mean()),
            "p_upper": float((1 + (null >= observed).sum()) / (count + 1))}
