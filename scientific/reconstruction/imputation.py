"""PAUSED, unvalidated experimental mean-fill implementation; not imported by app.

The published protocol specifies LatNet expression estimation and median fallback;
mean/zero fill here is a separate comparator, not its reproduction.

Explicit training-reference mean imputation, applied to TF activities only.

No target expression is filled. Available targets are a reported subset of the
frozen target groups; the network, centering means and scaler never refit on queries.
This module is isolated from the production app and does not certify compatibility.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scientific.metrics import assert_donor_disjoint


@dataclass
class FilledInfluence:
    values: pd.DataFrame
    computed_mask: pd.DataFrame
    imputed_mask: pd.DataFrame
    coverage: pd.DataFrame


def _allow_missing(frame):
    if frame.empty or not frame.index.is_unique or not frame.columns.is_unique:
        raise ValueError('Empty input or duplicate feature/sample identifiers')
    values=frame.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError('Infinite values are invalid, not missing measurements')


def reference_mean_fill(activity, mean, sd):
    """Scale finite raw activities, fill missing standardized values with zero.

    Missing rows/NaNs are tracked. Means and SDs must be known from training;
    no parameters are invented for TFs never calibrated in that reference.
    """
    _allow_missing(activity)
    if not mean.index.is_unique or not sd.index.is_unique or set(mean.index)!=set(sd.index):
        raise ValueError('Training statistics must have unique, identical feature identities')
    sd=sd.reindex(mean.index)
    if (not np.isfinite(mean.values).all() or not np.isfinite(sd.values).all() or (sd<=0).any()):
        raise ValueError('Finite training means and positive SDs are required for every feature')
    extra=activity.index.difference(mean.index)
    if len(extra):
        raise ValueError('Activities without training calibration cannot be silently included')
    aligned=activity.reindex(mean.index).astype(float)
    computed=aligned.notna()
    if (~computed.any(axis=0)).any():
        raise ValueError('No computable TF activity for at least one sample; do not rank an entirely imputed profile')
    standardized=aligned.sub(mean,axis=0).div(sd,axis=0)
    values=standardized.fillna(0.)
    imputed=~computed
    coverage=pd.DataFrame({'Computed_TFs':computed.sum(),'Imputed_TFs':imputed.sum(),
                           'Computed_TF_Fraction':computed.mean()})
    return FilledInfluence(values,computed,imputed,coverage)


@dataclass
class AvailableActivities:
    values: pd.DataFrame
    observed_activated_targets: pd.DataFrame
    observed_repressed_targets: pd.DataFrame
    activated_target_fraction: pd.DataFrame
    repressed_target_fraction: pd.DataFrame
    reason: pd.DataFrame
    reference_sha256: str


def _group_stats(values):
    observed=np.isfinite(values)
    count=observed.sum(axis=0)
    mean=np.divide(np.where(observed,values,0.).sum(axis=0),count,
                   out=np.full(values.shape[1],np.nan),where=count>0)
    residual=np.where(observed,values-mean,0.)
    variance=np.divide((residual**2).sum(axis=0),count-1,
                       out=np.full(values.shape[1],np.nan),where=count>1)
    return count,mean,variance


def infer_available_targets(reference, expression, *, units, domain, evaluation_donors=None):
    """Query-specific observed subsets of fixed targets, with explicit support counts.

    This is a new documented missing-data policy, not the strict prototype's
    complete-target transform. An activity is uncomputable with <2 targets on
    either side or an undefined Welch denominator. Such values remain NaN here.
    """
    _allow_missing(expression)
    if units!=reference.units or domain!=reference.domain:
        raise ValueError('Expression units/reference domain mismatch')
    if evaluation_donors is not None:
        assert_donor_disjoint(list(reference.fit_donors),list(evaluation_donors))
    features=list(reference.requested_features)
    result=pd.DataFrame(np.nan,index=features,columns=expression.columns)
    nact=pd.DataFrame(0,index=features,columns=expression.columns)
    nrep=nact.copy()
    fact=result.copy()
    frep=result.copy()
    reasons=pd.DataFrame('no_training_target_definition',index=features,columns=expression.columns)
    required=sorted({g for groups in reference.targets.values() for group in groups for g in group})
    if not set(required).issubset(reference.gene_mean.index):
        raise ValueError('Frozen centering parameters are missing for reference target genes')
    centered=expression.reindex(required).astype(float).sub(reference.gene_mean.loc[required],axis=0)
    for tf,(act,rep) in reference.targets.items():
        na,ma,va=_group_stats(centered.loc[act].values)
        nr,mr,vr=_group_stats(centered.loc[rep].values)
        with np.errstate(divide='ignore',invalid='ignore'):
            denominator=np.sqrt(va/na+vr/nr)
            statistic=(ma-mr)/denominator
        valid=(na>=2)&(nr>=2)&(denominator>0)&np.isfinite(statistic)
        result.loc[tf]=np.where(valid,statistic,np.nan)
        nact.loc[tf]=na
        nrep.loc[tf]=nr
        fact.loc[tf]=na/len(act)
        frep.loc[tf]=nr/len(rep)
        label=np.where(valid,'computed_partial_targets','undefined_welch')
        label=np.where((na<2)|(nr<2),'insufficient_measured_targets',label)
        label=np.where(valid&(na==len(act))&(nr==len(rep)),'computed_complete_targets',label)
        reasons.loc[tf]=label
    return AvailableActivities(result,nact,nrep,fact,frep,reasons,
                               reference.manifest()['configuration_sha256'])


@dataclass
class ImputedProjection:
    filled: FilledInfluence
    activity_evidence: AvailableActivities
    policy: str='training_reference_mean_at_TF_level; standardized_zero'


def project_with_mean_imputation(reference, scaler, expression, *, units, domain, evaluation_donors=None):
    digest=reference.manifest()['configuration_sha256']
    if scaler.gene_reference_sha256!=digest:
        raise ValueError('Gene-reference and activity-scaler configurations do not match')
    if set(scaler.mean.index)!=set(reference.requested_features):
        raise ValueError('Every requested TF requires training calibration; do not invent statistics for never-observed TFs')
    evidence=infer_available_targets(reference,expression,units=units,domain=domain,
                                     evaluation_donors=evaluation_donors)
    filled=reference_mean_fill(evidence.values,scaler.mean,scaler.sd)
    filled.coverage['TFs_Computed_From_Partial_Targets']=evidence.reason.eq('computed_partial_targets').sum()
    return ImputedProjection(filled,evidence)
