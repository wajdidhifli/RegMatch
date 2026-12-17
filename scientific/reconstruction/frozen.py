"""Frozen gene-reference projection prototype. No implicit unit conversion/imputation.

Units denote already normalized expression, not raw counts. Cross-platform
compatibility is not assumed. Parameters are fitted once on specified training
samples and reused without adapting to query batches.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from scientific.metrics import validate_matrix, assert_donor_disjoint, canonical_hash
import hashlib


def matrix_hash(frame):
    identities=canonical_hash({'genes':frame.index.tolist(),'samples':frame.columns.tolist()})
    digest=hashlib.sha256(identities.encode())
    digest.update(np.asarray(frame.values,dtype='<f8').tobytes())
    return digest.hexdigest()


@dataclass
class FrozenReference:
    gene_mean: pd.Series
    targets: dict
    requested_features: tuple
    units: str
    domain: str
    fit_donors: tuple
    fit_samples: tuple
    expression_hash: str
    network_hash: str
    training_matrix_sha256: str

    def manifest(self):
        data={'status':'reconstructed_candidate_not_published_space_certified',
              'units':self.units,'reference_domain':self.domain,'gene_mean':self.gene_mean.to_dict(),
              'targets':self.targets,'requested_features':list(self.requested_features),
              'fit_donors':list(self.fit_donors),'fit_samples':list(self.fit_samples),
              'expression_hash':self.expression_hash,'network_hash':self.network_hash,
              'training_matrix_sha256':self.training_matrix_sha256,
              'fitted_features':list(self.targets),
              'complete_requested_feature_contract':set(self.targets)==set(self.requested_features),
              'centering':'fixed training gene means; no query-batch fitting',
              'statistic':'Welch activated vs repressed target t statistic',
              'missing_policy':'error; never impute target expression or TF activities'}
        data['configuration_sha256']=canonical_hash(data)
        return data

    def transform(self, expression, *, units, domain, evaluation_donors=None):
        validate_matrix(expression)
        if units != self.units or domain != self.domain:
            raise ValueError('Expression units/reference domain mismatch; cross-platform transfer must be validated explicitly')
        if evaluation_donors is not None:
            assert_donor_disjoint(list(self.fit_donors),list(evaluation_donors))
        required=sorted({g for pair in self.targets.values() for genes in pair for g in genes})
        missing=set(required)-set(expression.index)
        if missing:
            raise ValueError(f'Missing {len(missing)} frozen target genes; do not change the target universe per query')
        centered=expression.loc[required].sub(self.gene_mean.loc[required],axis=0)
        rows=[]
        for act,rep in self.targets.values():
            rows.append(ttest_ind(centered.loc[act].values,centered.loc[rep].values,
                                  equal_var=False,axis=0).statistic)
        result=pd.DataFrame(rows,index=list(self.targets),columns=expression.columns)
        validate_matrix(result)
        return result


def fit_reference(expression, edges, requested_features, *, units, domain, sample_donors,
                  expression_hash, network_hash, allow_partial=False):
    """Fit only the explicit training matrix. Completeness required by default."""
    validate_matrix(expression)
    if units not in {'log2_TPM_plus1','log2_FPKM_plus1','normalized_log2_microarray'}:
        raise ValueError('An explicit supported normalized-expression unit declaration is required')
    if not isinstance(domain,str) or not domain.strip():
        raise ValueError('A documented reference/preprocessing domain is required')
    if set(sample_donors) != set(expression.columns):
        raise ValueError('Every training sample must have a donor identity')
    donors=pd.Series(sample_donors).reindex(expression.columns)
    if donors.isna().any() or donors.astype(str).str.strip().eq('').any():
        raise ValueError('Missing training donor identity')
    if len(expression.columns)<2:
        raise ValueError('Training reference requires multiple samples')
    if len(set(requested_features)) != len(requested_features) or not len(requested_features):
        raise ValueError('Requested features must be unique and nonempty')
    targets={}
    unsupported=[]
    for tf in requested_features:
        local=edges[edges.regulator.eq(tf)]
        a=sorted(set(local.loc[local.sign.eq(1),'target']) & set(expression.index))
        b=sorted(set(local.loc[local.sign.eq(-1),'target']) & set(expression.index))
        if len(a)<2 or len(b)<2:
            unsupported.append(tf)
        else:
            targets[tf]=(a,b)
    if unsupported and not allow_partial:
        raise ValueError(f'{len(unsupported)} requested TFs have insufficient measured targets; complete-feature reference not fitted')
    if not targets:
        raise ValueError('No supported regulators')
    return FrozenReference(expression.mean(axis=1),targets,tuple(requested_features),units,domain,
                           tuple(sorted(set(donors))),tuple(expression.columns),expression_hash,network_hash,
                           matrix_hash(expression))


@dataclass
class FrozenActivityScale:
    mean: pd.Series
    sd: pd.Series
    gene_reference_sha256: str

    def transform(self, influence):
        influence=validate_matrix(influence,self.mean.index)
        return influence.sub(self.mean,axis=0).div(self.sd,axis=0)


def fit_activity_scale(reference, training_expression):
    if tuple(training_expression.columns)!=reference.fit_samples or matrix_hash(training_expression)!=reference.training_matrix_sha256:
        raise ValueError('Activity scaling must use exactly the recorded training reference samples')
    # Reference mean and targets stay frozen; no query fitting is performed.
    activity=reference.transform(training_expression,units=reference.units,domain=reference.domain)
    sd=activity.std(axis=1,ddof=0)
    if (sd<=1e-12).any():
        raise ValueError('Training activity variance is insufficient; do not silently drop or impute features')
    return FrozenActivityScale(activity.mean(axis=1),sd,reference.manifest()['configuration_sha256'])


def project_query(reference, scaler, expression, *, units, domain, evaluation_donors=None,
                  allow_partial_diagnostic=False):
    """Apply the two frozen stages only when their provenance hashes agree."""
    if scaler.gene_reference_sha256 != reference.manifest()['configuration_sha256']:
        raise ValueError('Gene-reference and activity-scaler configurations do not match')
    if set(reference.targets)!=set(reference.requested_features) and not allow_partial_diagnostic:
        raise ValueError('Incomplete requested feature contract; partial projection requires explicit diagnostic mode')
    activity=reference.transform(expression,units=units,domain=domain,evaluation_donors=evaluation_donors)
    return scaler.transform(activity)
