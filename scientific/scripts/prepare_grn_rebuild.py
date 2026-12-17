"""Prepare isolated GBM pyhlicorn inputs; never launch inference or alter the app."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import os
import subprocess

import numpy as np
import pandas as pd
import pyhlicorn


def main():
    root = Path(__file__).resolve().parents[2]
    parent = root.parent
    cregmap = Path(os.environ.get("GBM_CREGMAP_ROOT") or (parent if (parent / "GBMcRegMap").is_dir() else parent / "gbm-cregmap"))
    out = root / "scientific/reports/grn_rebuild"
    out.mkdir(parents=True, exist_ok=True)
    expr_path = root / "scientific/reports/g1/r_assets/ccle_expression.csv"
    tf_source = cregmap / "GBMcRegMap/data/HumanTF.rda"
    # Preserve the distributed IDs, including literal NA. Numeric LN235 linkage
    # is documented elsewhere and is not independent identity verification.
    expr = pd.read_csv(expr_path, index_col=0, keep_default_na=False)
    values = expr.to_numpy(dtype=float)
    if expr.shape[1] != 42 or not expr.index.is_unique or not expr.columns.is_unique:
        raise ValueError("Expected unique gene/sample IDs and 42 source columns")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite source expression; no automatic filling permitted")
    result = subprocess.run(
        ["Rscript", "-e", 'a<-commandArgs(TRUE); e<-new.env(); load(a[1],envir=e); stopifnot(is.character(e$HumanTF)); writeLines(e$HumanTF,a[2])',
         str(tf_source), str(out / "candidate_tf_source.txt")],
        check=True, capture_output=True, text=True,
    )
    source_tfs = (out / "candidate_tf_source.txt").read_text().splitlines()
    genes = set(expr.index)
    tfs = sorted(set(source_tfs) & genes)
    targets = sorted(genes)
    (out / "candidate_tfs.txt").write_text("\n".join(tfs) + "\n")
    (out / "targets.txt").write_text("\n".join(targets) + "\n")
    # The 539 published features are downstream reporting requirements, not
    # the candidate TF universe for discovery.
    original_edges = pd.read_csv(root / "scientific/reports/g1/r_assets/network_edges.csv")
    original_tfs = set(original_edges.regulator)
    package = Path(pyhlicorn.__file__).parent
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    files = [expr_path, tf_source, out / "candidate_tf_source.txt",
             out / "candidate_tfs.txt", out / "targets.txt", Path(__file__)]
    manifest = {
        "status": "prepared_only_not_run_not_adopted",
        "purpose": "Isolated reconstruction candidate; not exact historical reproduction",
        "pyhlicorn_version": importlib.metadata.version("pyhlicorn"),
        "package_python_source_sha256": {str(p.relative_to(package)): sha(p) for p in sorted(package.rglob("*.py"))},
        "input_sha256": {str(p.relative_to(root)) if p.is_relative_to(root) else str(p): sha(p) for p in files},
        "expression_shape": list(expr.shape), "source_tf_count": len(source_tfs),
        "measured_candidate_tf_count": len(tfs), "explicit_target_count": len(targets),
        "constant_expression_rows": int((np.ptp(values, axis=1) == 0).sum()),
        "negative_expression_values": int((values < 0).sum()),
        "source_sample_ids": list(expr.columns),
        "unverified_biological_sample_id": "NA",
        "stored_network_regulators_absent_from_measured_candidate_list": sorted(original_tfs - set(tfs)),
        "candidate_parameters": {"min_gene_support": 0.3, "min_coreg_support": 0.2,
            "max_coreg": 3, "search_thresh": 0.55, "n_grn": 100,
            "sigma": 1.0, "linear_scoring": "lm", "min_r2": None},
        "parameter_note": "Five stored network parameters reused as a starting candidate; sigma/scoring are explicit CLI conventions, not recovered historical settings.",
        "remaining_gates": ["Candidate-space/resource profiling before full inference",
            "Verify candidate export completeness and retention of R2/signs",
            "Document refinement and R2 target supplementation independently",
            "Compare network coverage/stability and patient-space compatibility"],
        "external_evaluation_allowed": False, "production_adoption_allowed": False,
    }
    (out / "preflight.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ["status", "expression_shape", "source_tf_count", "measured_candidate_tf_count", "explicit_target_count", "constant_expression_rows", "negative_expression_values"]}, indent=2))


if __name__ == "__main__":
    main()
