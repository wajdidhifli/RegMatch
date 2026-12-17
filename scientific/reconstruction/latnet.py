"""Isolated reference-fitted LatNet expected-expression adapter.

Implements the linear main effects and within-sign product terms in the archived
LatNet .estimatePerturbation routine. Does not use its clipped activity function.
Selected programs are fixed inputs; no query-based refitting or recursive imputation.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scientific.metrics import assert_donor_disjoint, canonical_hash


def members(value):
    return tuple(dict.fromkeys(str(value).split())) if pd.notna(value) and str(value)!='EMPTY' else ()


def design(expression, activators, repressors):
    predictors=activators+repressors
    if len(set(predictors))!=len(predictors):
        raise ValueError('A predictor occurs on both sides; program requires explicit adjudication')
    missing=set(predictors)-set(expression.index)
    if missing:raise ValueError('Missing required measured predictor genes')
    x=expression.loc[list(predictors)].T.to_numpy(dtype=float)
    columns=[np.ones(len(expression.columns)),*list(x.T)]
    names=['intercept',*predictors]
    if len(activators)>1:
        columns.append(expression.loc[list(activators)].prod(axis=0).to_numpy())
        names.append('coact_product')
    if len(repressors)>1:
        columns.append(expression.loc[list(repressors)].prod(axis=0).to_numpy())
        names.append('corep_product')
    return np.column_stack(columns),names


@dataclass
class LatNetPrediction:
    target: str
    activators: tuple
    repressors: tuple
    coefficients: np.ndarray
    feature_names: tuple
    fit_donors: tuple
    domain: str
    reference_sha256: str

    def manifest(self):
        state={'target':self.target,'activators':list(self.activators),'repressors':list(self.repressors),
            'coefficients':self.coefficients.tolist(),'features':list(self.feature_names),
            'fit_donors':list(self.fit_donors),'domain':self.domain,
            'reference_sha256':self.reference_sha256,'query_fitting':False}
        state['sha256']=canonical_hash(state)
        return state

    def predict(self, expression, *, domain, evaluation_donors=None):
        if domain!=self.domain:raise ValueError('Reference/query preprocessing domain mismatch')
        if evaluation_donors is not None:
            assert_donor_disjoint(list(self.fit_donors),list(evaluation_donors))
        if not expression.index.is_unique or not expression.columns.is_unique:
            raise ValueError('Duplicate gene/sample identifiers')
        x,names=design(expression,self.activators,self.repressors)
        if tuple(names)!=self.feature_names:raise ValueError('Predictor definition mismatch')
        if not np.isfinite(x).all():raise ValueError('Predictor values must be measured and finite')
        return pd.Series(x@self.coefficients,index=expression.columns,name=self.target)


def fit_prediction(program, reference, *, donors, domain, reference_sha256):
    target=str(program['Target'])
    act,rep=members(program['coact']),members(program['corep'])
    if not act+rep:raise ValueError('No program predictors')
    if not reference.index.is_unique or not reference.columns.is_unique:
        raise ValueError('Duplicate reference gene/sample identifiers')
    if set(donors)!=set(reference.columns) or any(pd.isna(x) or not str(x).strip() for x in donors.values()):
        raise ValueError('Reference donor/sample identities are required')
    if not domain.strip():raise ValueError('Reference preprocessing domain is required')
    if target not in reference.index:raise ValueError('Response gene is absent from the reference')
    x,names=design(reference,act,rep)
    y=reference.loc[target].to_numpy(dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Nonfinite reference measurements')
    if len(y)<=x.shape[1] or np.linalg.matrix_rank(x)<x.shape[1]:
        raise ValueError('Insufficient residual degrees of freedom or rank-deficient reference program')
    coefficients=np.linalg.lstsq(x,y,rcond=None)[0]
    return LatNetPrediction(target,act,rep,coefficients,tuple(names),tuple(sorted(set(donors.values()))),
                             domain,reference_sha256)


def median_fallback(activity, training_activity, *, training_donors, evaluation_donors=None):
    """Frozen training median adaptation; no evaluation-cohort median fitting."""
    if not training_donors or any(pd.isna(x) or not str(x).strip() for x in training_donors):
        raise ValueError('Training donor identities must be recorded')
    if evaluation_donors is not None:assert_donor_disjoint(list(training_donors),list(evaluation_donors))
    if not activity.index.is_unique or not activity.columns.is_unique or not training_activity.index.is_unique or not training_activity.columns.is_unique:
        raise ValueError('Duplicate identifiers')
    if np.isinf(activity.to_numpy(dtype=float)).any() or np.isinf(training_activity.to_numpy(dtype=float)).any():
        raise ValueError('Infinite activity is invalid, not a missing-value code')
    if set(activity.index)!=set(training_activity.index):raise ValueError('Activity feature sets differ')
    med=training_activity.median(axis=1).reindex(activity.index)
    if med.isna().any():raise ValueError('No training median for at least one regulator')
    missing=activity.isna()
    filled=activity.T.fillna(med).T
    return filled,missing,med
