"""Strict scientific checks independent of the production scoring implementation."""
import hashlib
import json
import numpy as np
import pandas as pd


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def validate_matrix(frame, required_features=None):
    if frame.empty or not frame.index.is_unique or not frame.columns.is_unique:
        raise ValueError("Empty matrix or duplicated feature/sample identifiers")
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite measurements; imputation must be explicitly audited")
    if required_features is not None and set(frame.index) != set(required_features):
        raise ValueError("Feature identities do not match the complete required contract")
    return frame if required_features is None else frame.loc[list(required_features)]


def paired_profile_metrics(reference, candidate):
    """Exact matching identities required; caller must explicitly scope partial audits."""
    validate_matrix(reference)
    candidate = validate_matrix(candidate, reference.index)
    if set(candidate.columns) != set(reference.columns):
        raise ValueError("Sample identities differ")
    candidate = candidate[reference.columns]
    x, y = reference.to_numpy(), candidate.to_numpy()
    mx, my = x.mean(axis=0), y.mean(axis=0)
    vx, vy = x.var(axis=0), y.var(axis=0)
    if (vx == 0).any() or (vy == 0).any():
        raise ValueError("Constant profiles have undefined Pearson similarity")
    cov = ((x - mx) * (y - my)).mean(axis=0)
    rho = cov / np.sqrt(vx * vy)
    cb = 2 * np.sqrt(vx * vy) / (vx + vy + (mx - my) ** 2)
    delta = y - x
    return pd.DataFrame({
        "pearson": rho, "ccc": rho * cb, "location_scale_agreement": cb,
        "mean_reference": mx, "mean_candidate": my,
        "sd_reference": np.sqrt(vx), "sd_candidate": np.sqrt(vy),
        "mean_error": delta.mean(axis=0), "mae": np.abs(delta).mean(axis=0),
        "rmse": np.sqrt((delta ** 2).mean(axis=0)),
        "max_absolute_error": np.abs(delta).max(axis=0),
        "relative_l2_error": np.linalg.norm(delta, axis=0) / np.linalg.norm(x, axis=0),
    }, index=reference.columns)


def score_matrix(queries, candidates, metric="ccc"):
    """Queries x gallery; equivalent to production CCC/Pearson, including epsilon."""
    validate_matrix(queries)
    candidates = validate_matrix(candidates, queries.index)
    x, y = queries.to_numpy(), candidates.to_numpy()
    mx, my = x.mean(axis=0), y.mean(axis=0)
    dx, dy = x - mx, y - my
    cov = dx.T @ dy / len(x)
    if metric == "ccc":
        den = x.var(axis=0)[:, None] + y.var(axis=0)[None, :] + (mx[:, None] - my) ** 2
        scores = 2 * cov / (den + 1e-9)
    elif metric == "pearson":
        scores = (dx.T @ dy) / (np.linalg.norm(dx, axis=0)[:, None] *
                                np.linalg.norm(dy, axis=0)[None, :] + 1e-9)
    else:
        raise ValueError("Audit scorer supports CCC and Pearson only")
    return pd.DataFrame(scores, index=queries.columns, columns=candidates.columns)


def ranking_agreement(reference_scores, candidate_scores, k=5):
    if set(reference_scores.index) != set(candidate_scores.index) or set(reference_scores.columns) != set(candidate_scores.columns):
        raise ValueError("Ranking comparisons require identical queries and galleries")
    candidate_scores = candidate_scores.loc[reference_scores.index, reference_scores.columns]
    rows = []
    for sample in reference_scores.index:
        a = reference_scores.loc[sample].sort_values(ascending=False, kind="stable")
        b = candidate_scores.loc[sample].sort_values(ascending=False, kind="stable")
        rows.append({"query": sample, "top1_preserved": a.index[0] == b.index[0],
                     "topk_overlap": len(set(a.head(k).index) & set(b.head(k).index)) / min(k, len(a)),
                     "rank_spearman": a.rank().corr(b.rank())})
    return pd.DataFrame(rows).set_index("query")


def assert_donor_disjoint(fit_donors, evaluation_donors):
    if not fit_donors or not evaluation_donors:
        raise ValueError("Fit and evaluation donor identities must be recorded")
    if any(pd.isna(x) or str(x).strip() == "" for x in list(fit_donors) + list(evaluation_donors)):
        raise ValueError("Missing donor identity")
    overlap = set(fit_donors) & set(evaluation_donors)
    if overlap:
        raise ValueError(f"Donor leakage: {sorted(overlap)}")


def require_compatible(status, measured_features, expected_features):
    if status != "Published-space compatible":
        raise ValueError("Published-space evaluation requires demonstrated compatibility")
    if set(measured_features) != set(expected_features):
        raise ValueError("Complete measured feature contract required; do not silently impute")
