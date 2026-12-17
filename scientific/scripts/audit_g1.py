"""Reproducible G1 audit. Never computes paired-dataset retrieval outcomes.

Run: python -m scientific.scripts.audit_g1
R exports must first be generated with export_compatibility_assets.R.
"""
from pathlib import Path
import os
import importlib.metadata
import json
import platform
import re
import subprocess
import sys
import numpy as np
import pandas as pd
from scientific.metrics import (sha256, validate_matrix, paired_profile_metrics,
                                score_matrix, ranking_agreement, canonical_hash)

ROOT = Path(__file__).resolve().parents[2]
parent = ROOT.parent
cregmap = Path(os.environ.get("GBM_CREGMAP_ROOT") or (parent if (parent / "GBMcRegMap").is_dir() else parent / "gbm-cregmap"))
OUT = ROOT / "scientific/reports/g1"
MAN = ROOT / "scientific/manifests"
R = OUT / "r_assets"


def read(path):
    return pd.read_csv(path, index_col=0)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def scoped_comparison(name, reference, candidate):
    features = reference.index.intersection(candidate.index, sort=False)
    samples = reference.columns.intersection(candidate.columns, sort=False)
    a, b = reference.loc[features, samples], candidate.loc[features, samples]
    profiles = paired_profile_metrics(a, b)
    profiles.to_csv(OUT / f"{name}_profiles.csv")
    delta = b - a
    pd.DataFrame({"mean_bias": delta.mean(axis=1), "mae": delta.abs().mean(axis=1),
                  "reference_mean": a.mean(axis=1), "candidate_mean": b.mean(axis=1),
                  "reference_sd": a.std(axis=1, ddof=0), "candidate_sd": b.std(axis=1, ddof=0)
                  }).to_csv(OUT / f"{name}_feature_bias.csv")
    return {"compared_features": len(features), "compared_samples": len(samples),
            "missing_reference_features": reference.index.difference(candidate.index).tolist(),
            "missing_reference_samples": reference.columns.difference(candidate.columns).tolist(),
            "median_pearson": float(profiles.pearson.median()),
            "median_ccc": float(profiles.ccc.median()),
            "max_absolute_error": float(profiles.max_absolute_error.max()),
            "mean_absolute_error": float(profiles.mae.mean()),
            "median_relative_l2_error": float(profiles.relative_l2_error.median()),
            "status": "Partial numeric comparison; not a compatibility acceptance decision"}


def soft_samples(path):
    samples, record = [], None
    for line in path.read_text().splitlines():
        if line.startswith("^"):
            if record is not None:
                samples.append(record)
            record = {"gsm": line.split(" = ", 1)[1]} if line.startswith("^SAMPLE") else None
        elif record is not None and line.startswith("!Sample_") and " = " in line:
            key, value = line.split(" = ", 1)
            key = key.removeprefix("!Sample_")
            record[key] = (record[key] + " | " + value) if key in record else value
    if record is not None:
        samples.append(record)
    return samples


def external_manifests(atlas_ids):
    # Supplement headers only for the external cohort; no expression values or outcomes read.
    local = read(ROOT / "data/external/GSE141945/GSE141945_RNAseq.metadata.csv.gz")
    count_headers = pd.read_csv(ROOT / "data/external/GSE141945/GSE141945_RNAseq.counts.csv.gz", nrows=0).columns[1:]
    external_headers = {}
    for path in sorted((ROOT / "data/external/GSE303683").glob("*.xlsx")):
        for title in pd.read_excel(path, nrows=0).columns:
            if re.fullmatch(r"(?:Tumor|GO)\d+", str(title)):
                if title in external_headers:
                    raise ValueError("Duplicate external profile identifier")
                external_headers[title] = str(path.relative_to(ROOT))
    rows = []
    for study in ["GSE141945", "GSE303683"]:
        for sample in soft_samples(MAN / f"{study}.soft"):
            title = sample["title"]
            if study == "GSE141945":
                match = re.fullmatch(r"(\d+)([^_]*)_(Tumor|\d+wk)", title)
                if not match:
                    raise ValueError(f"Unparsed sample title: {title}")
                donor, region, time = match.groups()
                available = title in count_headers
                in_metadata = title in local.index
                source_file = "data/external/GSE141945/GSE141945_RNAseq.counts.csv.gz"
                idh, idh_evidence = "unknown", "No donor-level IDH annotation in supplied GEO/supplement metadata; clinical table required"
            else:
                match = re.fullmatch(r"(Tumor|Organoid) patient (\d+)", title)
                if not match:
                    raise ValueError(f"Unparsed sample title: {title}")
                kind, donor = match.groups()
                time, region = ("Tumor" if kind == "Tumor" else "2wk"), ""
                title = ("Tumor" if kind == "Tumor" else "GO") + donor
                available = title in external_headers
                in_metadata = True
                source_file = external_headers.get(title, "")
                idh, idh_evidence = "IDH-wildtype_study_reported", "PMC12922403 RNA-seq cohort N=11 GOwt; donor-specific clinical cross-check pending"
            rows.append({"study": study, "role": "development" if study == "GSE141945" else "external_reserved",
                         "sample_id": title, "geo_title": sample["title"], "gsm": sample["gsm"],
                         "donor": study + ":" + donor, "donor_local_id": donor, "region": region,
                         "timepoint": time, "model_type": "Tumor" if time == "Tumor" else "Organoid",
                         "culture_weeks": 0 if time == "Tumor" else int(time[:-2]),
                         "platform": sample.get("platform_id", "unknown"),
                         "characteristics": sample.get("characteristics_ch1", ""),
                         "processing": sample.get("data_processing", ""),
                         "growth_protocol": sample.get("growth_protocol_ch1", ""),
                         "expression_available": available, "supplement_metadata_available": in_metadata,
                         "expression_file": source_file, "idh_status": idh, "idh_evidence": idh_evidence,
                         "exact_atlas_id_overlap": sample["gsm"] in atlas_ids or title in atlas_ids,
                         "donor_overlap_status": "unresolved; absence of matching identifiers is not proof of donor independence",
                         "primary_eligibility": "pending_IDH_and_compatibility" if available else "excluded_missing_processed_expression",
                         "donor_grouping_evidence": "numeric prefix in deposited title; clinical identity confirmation pending"})
    samples = pd.DataFrame(rows)
    samples.to_csv(MAN / "paired_samples.csv", index=False)
    donors = []
    for (study, donor), group in samples.groupby(["study", "donor"], sort=True):
        available = group[group.expression_available]
        # Rule recorded before any new retrieval: 2wk only, lexicographic region,
        # primary tumor and organoid from the same region. Never pool regions as donors.
        tumors = available[available.model_type.eq("Tumor")]
        organoids = available[available.timepoint.eq("2wk")]
        regions = sorted(set(tumors.region) & set(organoids.region))
        region = regions[0] if regions else None
        query = tumors[tumors.region.eq(region)].sort_values("sample_id").head(1) if region is not None else tumors.iloc[:0]
        gallery = organoids[organoids.region.eq(region)].sort_values("sample_id").head(1) if region is not None else organoids.iloc[:0]
        eligibility = "excluded_missing_processed_expression" if available.empty else (
            "excluded_missing_2wk_pair" if query.empty or gallery.empty else "pending_IDH_and_compatibility")
        donors.append({"study": study, "donor": donor, "deposited_profiles": len(group),
                       "available_profiles": len(available), "regions": ";".join(sorted(set(group.region))),
                       "query_candidate": query.sample_id.iloc[0] if len(query) else "",
                       "organoid_candidate": gallery.sample_id.iloc[0] if len(gallery) else "",
                       "representative_rule": "2wk; lexicographically first region with both tumor and 2wk organoid",
                       "idh_status": group.idh_status.iloc[0], "primary_eligibility": eligibility,
                       "exact_atlas_id_overlap": bool(group.exact_atlas_id_overlap.any())})
    pd.DataFrame(donors).to_csv(MAN / "paired_donors.csv", index=False)
    return samples


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    patient = read(ROOT / "patient_influence_full.csv")
    normalized = read(ROOT / "patient_influence_full_norm.csv")
    raw = read(ROOT / "ccle_baselines.csv")
    stored = read(R / "ccle_raw_influence.csv")
    joint = read(R / "ccle_joint_influence.csv")
    recomputed = read(R / "ccle_cohort_centered.csv")
    uncentered = read(R / "ccle_uncentered.csv")
    metadata = read(ROOT / "reference_metadata.csv")
    active = read(ROOT / "reference_models_baselines.csv")[raw.columns]
    for matrix in [patient, normalized, raw, stored, joint, recomputed, uncentered, active]:
        validate_matrix(matrix)
    if patient.shape != (539, 1612) or raw.shape[1] != 42:
        raise ValueError("Reference dimensions changed; scientific contract requires review")
    mu, sd = patient.mean(axis=1), patient.std(axis=1, ddof=0)
    if (sd <= 0).any():
        raise ValueError("Constant reference features")
    reconstructed_normalized = patient.sub(mu, axis=0).div(sd, axis=0)
    edges = pd.read_csv(R / "network_edges.csv")
    exported_edges = pd.read_csv(ROOT / "data/network/gbm_coregnet_edges.csv")
    edge_columns = ["regulator", "target", "sign"]
    network_equal = edges[edge_columns].sort_values(edge_columns).reset_index(drop=True).equals(
        exported_edges[edge_columns].sort_values(edge_columns).reset_index(drop=True))
    if not network_equal:
        raise ValueError("Network edge export differs from source object")
    manifest = pd.DataFrame({"position": range(1, len(patient) + 1), "regulator": patient.index,
                             "in_raw_ccle": patient.index.isin(raw.index),
                             "in_joint_ccle": patient.index.isin(joint.index),
                             "in_recomputed_ccle": patient.index.isin(recomputed.index),
                             "patient_mean": mu.values, "patient_sd_ddof0": sd.values})
    for sign, name in [(1, "activated_targets"), (-1, "repressed_targets")]:
        counts = edges[edges.sign.eq(sign)].groupby("regulator").target.nunique()
        manifest[name] = manifest.regulator.map(counts).fillna(0).astype(int)
    manifest["legacy_model_imputed"] = ~manifest.in_raw_ccle
    manifest.to_csv(MAN / "features_539.csv", index=False)
    patient_manifest = read(ROOT / "patient_metadata.csv").reindex(patient.columns)
    patient_manifest.insert(0, "sample_id", patient.columns)
    patient_manifest["source"] = "mchRMO@influence"
    patient_manifest["gene_expression_reference"] = "not recovered"
    patient_manifest["donor_identity"] = "not independently resolved"
    patient_manifest.to_csv(MAN / "patients_1612.csv", index=False)
    crosswalk = pd.read_csv(R / "ccle_identity_crosswalk.csv", keep_default_na=False).set_index("normalized_id")
    models = metadata.reindex(raw.columns)[["Model_Type", "Source"]].copy()
    models.index.name = "model_id"
    models["source_object"] = "ccleRMO@influence"
    models["raw_measured_atlas_features"] = int(patient.index.isin(raw.index).sum())
    models["legacy_imputed_atlas_features"] = int((~patient.index.isin(raw.index)).sum())
    models["expression_identifier_match"] = models.index.isin(crosswalk.index)
    models["training_overlap_evidence"] = "Published 42-line network panel; 41 identity matches to supplied expression, LN235 unresolved versus NA column"
    models["independent_model_type_validation"] = False
    models.to_csv(MAN / "models_42.csv")
    raw_repro = scoped_comparison("centered_to_raw", stored, recomputed)
    uncentered_repro = scoped_comparison("uncentered_to_raw", stored, uncentered)
    joint_difference = scoped_comparison("raw_to_joint", joint, raw)
    scoped_comparison("joint_to_active_normalized", joint.sub(mu, axis=0).div(sd, axis=0), active)
    # Original published-space alternatives: comparison only, never change active library.
    joint_normalized = joint.sub(mu, axis=0).div(sd, axis=0)
    rank = ranking_agreement(score_matrix(normalized, active), score_matrix(normalized, joint_normalized))
    rank.to_csv(OUT / "active_vs_joint_ranking_agreement.csv")
    # Reproduction ranking check explicitly uses only actually shared measured rows/IDs.
    features = patient.index.intersection(stored.index).intersection(recomputed.index)
    ids = stored.columns.intersection(recomputed.columns)
    old = stored.loc[features, ids].sub(mu.loc[features], axis=0).div(sd.loc[features], axis=0)
    new = recomputed.loc[features, ids].sub(mu.loc[features], axis=0).div(sd.loc[features], axis=0)
    exact_rank = ranking_agreement(score_matrix(normalized.loc[features], old), score_matrix(normalized.loc[features], new))
    exact_rank.to_csv(OUT / "reproduced_partial_ranking_agreement.csv")
    imputed = patient.index.difference(raw.index)
    distributions = []
    for label, matrix in [("patient_raw", patient),
                          ("patient_raw_shared507", patient.loc[patient.index.intersection(raw.index)]),
                          ("patient_normalized", normalized),
                          ("ccle_raw_measured", raw.loc[raw.index.intersection(patient.index)]),
                          ("ccle_active_normalized", active), ("ccle_joint", joint),
                          ("ccle_joint_normalized", joint_normalized)]:
        distributions.append({"matrix": label, "features": len(matrix), "samples": len(matrix.columns),
                              "mean": matrix.to_numpy().mean(), "sd": matrix.to_numpy().std(),
                              "profile_mean_median": matrix.mean().median(),
                              "profile_sd_median": matrix.std(ddof=0).median(),
                              "min": matrix.to_numpy().min(), "max": matrix.to_numpy().max()})
    pd.DataFrame(distributions).to_csv(OUT / "distribution_summary.csv", index=False)
    pd.DataFrame({"raw_patient_mean": mu, "raw_patient_sd": sd,
                  "normalized_model_sd": active.std(axis=1, ddof=0),
                  "normalized_model_mean": active.mean(axis=1),
                  "raw_model_mean": raw.reindex(patient.index).mean(axis=1)
                  }).to_csv(OUT / "patient_model_feature_distributions.csv")
    # Numerical CCC decomposition on atlas-to-model pairs: no matched-model outcomes.
    pearson = score_matrix(normalized, active, "pearson")
    ccc = score_matrix(normalized, active, "ccc")
    denom = normalized.var(ddof=0).to_numpy()[:, None] + active.var(ddof=0).to_numpy()[None, :] + (normalized.mean().to_numpy()[:, None] - active.mean().to_numpy()[None, :]) ** 2
    cb = 2 * np.sqrt(normalized.var(ddof=0).to_numpy()[:, None] * active.var(ddof=0).to_numpy()[None, :]) / denom
    # Production epsilon prevents literal machine equality, but theory is identical for standardized profiles.
    zp = normalized.sub(normalized.mean(), axis=1).div(normalized.std(ddof=0), axis=1)
    zm = active.sub(active.mean(), axis=1).div(active.std(ddof=0), axis=1)
    equivalence_error = np.max(np.abs(score_matrix(zp, zm, "ccc").values - score_matrix(zp, zm, "pearson").values))
    samples = external_manifests(set(patient.columns))
    # Inventory records prior outputs by filenames/hashes only, never parses legacy retrieval scores.
    legacy = sorted((ROOT / "results/revised").glob("*GSE303683*"))
    write_json(OUT / "prior_external_exposure.json", {
        "status": "Pre-existing exploratory GSE303683 analyses; cannot claim historically untouched test cohort",
        "files": [{"path": str(p.relative_to(ROOT)), "sha256": sha256(p)} for p in legacy],
        "this_audit": "No legacy retrieval outcomes read; no external retrieval computed",
        "reporting_rule": "New locked configuration evaluation may be reported prospectively locked, with prior exposure disclosed; not wholly independent pristine confirmation"})
    summary = {
        "representation_status": "Unresolved",
        "patient_source_export_max_absolute_error": float(np.max(np.abs((patient - read(R / 'patient_influence.csv')).values))),
        "raw_ccle_source_export_max_absolute_error": float(np.max(np.abs((raw - stored).values))),
        "saved_patient_normalization_max_absolute_error": float(np.max(np.abs((normalized - reconstructed_normalized).values))),
        "network_edge_export_identical": network_equal, "network_regulators": int(edges.regulator.nunique()),
        "network_targets": int(edges.target.nunique()), "signed_edges": len(edges),
        "centered_ccle_reproduction": raw_repro, "uncentered_ccle_reproduction": uncentered_repro,
        "raw_vs_joint_profiles": joint_difference,
        "legacy_imputed_features": imputed.tolist(),
        "legacy_imputed_max_absolute_normalized_value": float(active.loc[imputed].abs().values.max()),
        "active_vs_joint_top1_preserved": float(rank.top1_preserved.mean()),
        "active_vs_joint_top5_overlap_mean": float(rank.topk_overlap.mean()),
        "partial_reproduction_top1_preserved": float(exact_rank.top1_preserved.mean()),
        "partial_reproduction_scope": {"features": len(features), "models": len(ids)},
        "location_scale_agreement_median": float(np.median(cb)),
        "per_profile_z_ccc_vs_pearson_max_difference_production_epsilon": float(equivalence_error),
        "single_sample_fixed_ccle_mean_check": scoped_comparison("fixed_ccle_mean_single_sample",
            recomputed[['A1207']], read(R / 'ccle_single_fixed_ccle_mean.csv')),
        "paired_metadata": samples.groupby('study').agg(profiles=('sample_id','size'),
            available_profiles=('expression_available','sum'), donors=('donor','nunique'),
            exact_atlas_id_overlaps=('exact_atlas_id_overlap','sum')).to_dict('index'),
        "blockers": ["Patient gene expression matrix and centering means not recovered",
                     "Patient expression gene universe and original generating workflow not recovered",
                     "Raw CCLE and stored joint-map model values are not numerically identical",
                     "32 legacy model features are imputed, not measured",
                     "One expression column is NA; LN235 identity linkage unresolved",
                     "Development donor IDH eligibility and cross-study donor identities require clinical verification",
                     "Prior exploratory external analyses require transparent disclosure"],
        "external_retrieval_executed": False, "production_assets_modified": False}
    write_json(OUT / "audit_summary.json", summary)
    search = subprocess.run(['git', '-C', str(cregmap), 'log', '--all', '--format=%h %s',
                             '-G', 'regulatorInfluence|is.scaled|minTarg', '--', 'GBMcRegMap', 'Figures_code'],
                            capture_output=True, text=True, check=True)
    write_json(OUT / 'history_search.json', {
        'command': search.args, 'matching_commit_headers': search.stdout.splitlines(),
        'scope': 'Reachable local branches/history for published app and figure sources; not untracked author data or remote private storage',
        'interpretation': 'No recovered patient expression-generating step from this search'})
    inputs = [ROOT / p for p in ['patient_influence_full.csv','patient_influence_full_norm.csv',
        'ccle_baselines.csv','reference_models_baselines.csv','reference_metadata.csv','patient_metadata.csv',
        'patient_reference_stats.csv','data/quality/excluded_reference_samples.csv']]
    inputs += list((ROOT / 'data/external').rglob('*')) + list((cregmap / 'GBMcRegMap/data').glob('*.rda'))
    inputs += list(MAN.glob('*.soft')) + list((ROOT / 'scientific').glob('*.py')) + list((ROOT / 'scientific/scripts').glob('*.*'))
    inputs += [ROOT / p for p in ['scientific/config/benchmark_v1.json',
        'scientific/scripts/inventory_r_objects.R',
        'core.py','app.py','visualization.py','workflow_extensions.py','infer_influence.R',
        'consolidate_models.py','validation.py','pytest.ini']]
    inputs += list((ROOT/'tests/scientific').glob('*.py')) + list((ROOT/'tests/baseline').glob('*.py'))
    inputs += [MAN/name for name in ['features_539.csv','patients_1612.csv','models_42.csv',
                                     'paired_samples.csv','paired_donors.csv']]
    inputs += list(R.glob('*')) + [cregmap / 'GBMcRegMap/R/fct_defineClasses.R']
    inputs = sorted(set(inputs), key=str)
    inventory = [{"path": str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),
                  "bytes": p.stat().st_size, "sha256": sha256(p)} for p in inputs if p.is_file()]
    pd.DataFrame(inventory).to_csv(MAN / "asset_hashes.csv", index=False)
    environment = {"python": sys.version, "platform": platform.platform(),
                   "packages": {n: importlib.metadata.version(n) for n in ['numpy','pandas','scipy','openpyxl']},
                   "seed": 20261115, "parameter_version": "G1-v1", "inputs": inventory,
                   "external_evaluation_locked": False, "external_evaluation_executed": False}
    environment['audit_configuration_sha256'] = canonical_hash(environment)
    write_json(OUT / "reproducibility.json", environment)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
