"""Sample-wise rank-normalized CoRegNet-style signed target contrasts.

The fixed network is reused; no pairing labels, cohort centering or patient
outcome data enter the transformation. This is a new preprocessing mode, not
numerically interchangeable with the legacy atlas influence vectors.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata

DEFAULT_NETWORK = (
    Path(__file__).resolve().parent / "data/network/gbm_coregnet_edges.csv"
)


def rank_normalize(expression):
    if not expression.index.is_unique or not expression.columns.is_unique:
        raise ValueError("Expression gene and sample identifiers must be unique.")
    x = expression.to_numpy(dtype=float)
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Provide finite nonnegative counts, TPM, or FPKM.")
    if (np.ptp(x, axis=0) <= 1e-12).any():
        raise ValueError("Constant expression samples cannot be projected.")
    return pd.DataFrame(
        ndtri((rankdata(x, axis=0, method="average") - 0.5) / len(x)),
        index=expression.index,
        columns=expression.columns,
    )


def infer_influence(
    expression, network_path=DEFAULT_NETWORK, min_targets=11, min_coverage=0.5
):
    """Welch t-statistic between activating and repressing targets per sample.

    Require >=11 measured targets per sign (CoRegNet's strict >10 default)
    and >=50% of each signed regulon. Missing regulons remain absent.
    """
    if min_targets < 2 or not 0 < min_coverage <= 1:
        raise ValueError("Invalid target-count or coverage threshold.")
    z = rank_normalize(expression)
    edges = pd.read_csv(network_path)
    required = {"regulator", "target", "sign"}
    if not required.issubset(edges) or not edges["sign"].isin([-1, 1]).all():
        raise ValueError("Network requires regulator, target, and sign (+1/-1).")
    edges = edges.drop_duplicates(["regulator", "target", "sign"])
    records, coverage = {}, []
    for reg, e in edges.groupby("regulator", sort=True):
        groups = []
        counts = {}
        eligible = True
        for sign, label in [(1, "activating"), (-1, "repressing")]:
            targets = pd.Index(e.loc[e.sign == sign, "target"])
            found = targets.intersection(z.index)
            cov = len(found) / len(targets) if len(targets) else 0.0
            counts.update(
                {
                    f"{label}_total": len(targets),
                    f"{label}_measured": len(found),
                    f"{label}_coverage": cov,
                }
            )
            eligible &= len(found) >= min_targets and cov >= min_coverage
            groups.append(z.loc[found].to_numpy())
        if eligible:
            a, b = groups
            se = np.sqrt(
                a.var(axis=0, ddof=1) / len(a) + b.var(axis=0, ddof=1) / len(b)
            )
            score = np.divide(
                a.mean(axis=0) - b.mean(axis=0),
                se,
                out=np.full(z.shape[1], np.nan),
                where=se > 1e-15,
            )
            if not np.isfinite(score).all():
                bad_samples = expression.columns[~np.isfinite(score)].tolist()
                raise ValueError(
                    f"Nonfinite contrast for {reg} in samples {bad_samples}; reject invalid profiles rather than changing the feature set."
                )
            records[reg] = score
        coverage.append({"regulator": reg, **counts, "eligible": bool(eligible)})
    if len(records) < 3:
        raise ValueError("Fewer than three informative regulons pass coverage checks.")
    result = pd.DataFrame.from_dict(records, orient="index", columns=expression.columns)
    result.index.name = "regulator"
    return result, pd.DataFrame(coverage).set_index("regulator")
