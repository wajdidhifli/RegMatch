"""Summarize recovered original-source cohorts; no preprocessing compatibility claim."""
from pathlib import Path
import json
import pandas as pd
from scientific.metrics import sha256

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'scientific/reports/published_pipeline'


def main():
    inventory=pd.read_csv(OUT/'gliovis/source_inventory.csv')
    links=pd.read_csv(OUT/'gliovis/atlas_sample_links.csv')
    atlas=pd.read_csv(ROOT/'patient_influence_full.csv',index_col=0)
    if links.atlas_id.duplicated().any():raise ValueError('Multiple sources match an atlas identity')
    missing=atlas.columns.difference(links.atlas_id)
    pd.DataFrame({'atlas_id':missing,'status':'not linked in pinned GlioVis release'}).to_csv(OUT/'gliovis/missing_atlas_profiles.csv',index=False)
    stats=pd.DataFrame({'reference_mean':atlas.mean(axis=1),'reference_median':atlas.median(axis=1),
                        'reference_sd_ddof0':atlas.std(axis=1,ddof=0)})
    stats['median_fallback_in_mean_standardized_space']=(stats.reference_median-stats.reference_mean)/stats.reference_sd_ddof0
    stats.to_csv(OUT/'legacy_reference_median_diagnostic.csv')
    result={'source_repository_commit':json.loads((ROOT/'scientific/sources/gliovis/repository_manifest.json').read_text())['commit'],
        'cohorts_recovered':len(inventory),'atlas_profiles_linked':links.atlas_id.nunique(),
        'original_atlas_profiles':len(atlas.columns),'exact_links':int(links.match_type.eq('exact').sum()),
        'punctuation_normalized_links':int(links.match_type.ne('exact').sum()),
        'missing_atlas_profiles':missing.tolist(),
        'independent_donors_verified':False,'historical_release_equivalence_verified':False,
        'published_space_compatibility':'Unresolved',
        'mean_absolute_legacy_median_z':float(stats.median_fallback_in_mean_standardized_space.abs().mean()),
        'max_absolute_legacy_median_z':float(stats.median_fallback_in_mean_standardized_space.abs().max()),
        'median_diagnostic_scope':'Stored reference influences only; not calibration of new expression projections',
        'remaining_work':['Restore R-syntactic gene names unambiguously and verify annotation',
            'Reconcile source processing/centering and source release differences',
            'Resolve R2 target supplementation before claiming the published full method',
            'Validate reference prediction transfer and donor-level independence'],
        'production_changed':False,'external_retrieval_run':False}
    result['source_sha256']={str(p.relative_to(ROOT)):sha256(p) for p in [Path(__file__),
        OUT/'gliovis/source_inventory.csv',OUT/'gliovis/atlas_sample_links.csv',
        ROOT/'scientific/sources/gliovis/download_receipt.json']}
    (OUT/'gliovis_recovery_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
