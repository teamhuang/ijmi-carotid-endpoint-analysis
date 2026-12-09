
# IJMI reproduction package

This package corresponds to the IJMI revision of the carotid endpoint data-quality study. It separates empirical results from synthetic software tests.

Public repository: https://github.com/teamhuang/ijmi-carotid-endpoint-analysis

## Reproduce the audit

```text
python scripts/endpoint_quality_audit.py --input <endpoint_csv> --config config/endpoint_definitions.json --output results/endpoint_audit.json
python tests/test_endpoint_quality_audit.py
```

The synthetic test intentionally introduces a duplicate identifier, missing and partial segment coverage, an extreme IMT value, an invalid probability, and endpoint discordance. These injected findings are software tests and are not patient-data findings.

## Reproduce the empirical analysis

The `scripts` directory contains the fixed-score, paired endpoint, support, imputation and simulation scripts. The result files in `results` and figures in `figures` are generated outputs. Source CSV/XLSX files are intentionally excluded from the public Git repository because their redistribution requires confirmation of the applicable data-use permissions. For an authorized local reproduction, place the files in a private directory and set `CAROTID_DATA_DIR` to that directory before running data-dependent scripts. The upgrade analysis additionally reports Brier skill-score bootstrap intervals, complete-case comparisons, exploratory discordance factors, cross-fitted intercept recalibration, bidirectional endpoint relabelling, controlled segment-missingness stress tests and Figure 4.

## Scope

The package does not claim independent clinical validation, live workflow evaluation, user testing, patient impact assessment or resolution of the PROLOGUE field provenance uncertainty. Those are prerequisites for a later implementation study.
## Final strengthening analyses

Run `python scripts/ijmi_final_upgrade.py` to reproduce the cross-fitted recalibration, bidirectional relabelling and segment-missingness stress-test outputs. These are governance analyses and stress tests, not independent clinical validation.

The final reporting outputs include the original fixed-model comparator, pooled five-fold held-out recalibration results with participant-level bootstrap intervals, bidirectional relabelling Table S19, and boundary-condition Table S20.
Run `python scripts/boundary_validation.py` for threshold, non-numeric, probability-boundary, simultaneous-flag, row-order and alternative-configuration checks. These checks verify software behavior and are not clinical diagnostic accuracy estimates.


The configuration-driven audit now accepts optional `cca_fields` and reports CCA-scope availability, CCA-versus-six-segment discordance and C ≤ S nesting violations; `scripts/cca_scope_check_validation.py` provides a deterministic validation.

The package also includes the post hoc anatomical-scope harmonization analysis: `scripts/cca_semantic_analysis.py`, `results/cca_semantic_comparison_full.json`, `results/cca_semantic_metrics.csv`, `results/cca_semantic_agreement.csv`, and `results/cca_joint_patterns.csv`. It uses the verified bilateral CCA maximum-IMT fields and a 2,000-replicate paired bootstrap with seed 20261213. The checked CCA field names and provenance are documented in the manuscript and supplementary material; the underlying source data remain access-controlled.


## Final reproduction entry points
Run `scripts/cca_semantic_analysis.py`, `scripts/segment_missingness_stress_corrected.py`, `scripts/controlled_validation.py` and `scripts/boundary_validation.py` in the package environment. The CCA script writes the unified JSON/CSV outputs and asserts point-estimate additivity across D−C, C−S and D−S for every performance metric. The package is supplied with the manuscript; no claim of independent clinical validation or user evaluation is made.
