# Reproduction

## Frozen sources

- Extraction: `/data/code/FastWAM/audit_runs/first_step_scalar_20260914_v5/source`
- Analysis/verifier: `/data/code/FastWAM/audit_runs/first_step_scalar_20260914_v5/analysis_source_v2`
- Raw features: `/data/ckpt/FastWAM/audits/20260914_first_step_scalar_v5`
- Analysis artifacts: `/data/code/FastWAM/audit_runs/first_step_scalar_20260914_v5/analysis`

Before Python, export the CUDA driver-library workaround:

```bash
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

## Verify frozen source

```bash
.venv/bin/python scripts/snapshot_refinement_source.py --verify \
  audit_runs/first_step_scalar_20260914_v5/source
.venv/bin/python scripts/snapshot_refinement_source.py --verify \
  audit_runs/first_step_scalar_20260914_v5/analysis_source_v2
```

## Recompute analysis

```bash
export MPLCONFIGDIR=/tmp/fastwam-first-step-scalar-v5-mpl
export PYTHONPATH="/data/code/FastWAM/audit_runs/first_step_scalar_20260914_v5/analysis_source_v2:/data/code/FastWAM/audit_runs/first_step_scalar_20260914_v5/analysis_source_v2/src:/data/code/FastWAM/audit_runs/first_step_scalar_20260914_v5/analysis_source_v2/experiments/libero"
.venv/bin/python \
  audit_runs/first_step_scalar_20260914_v5/analysis_source_v2/experiments/libero/analyze_first_step_scalar_audit.py \
  --features /data/ckpt/FastWAM/audits/20260914_first_step_scalar_v5 \
  --output audit_runs/first_step_scalar_20260914_v5/analysis
```

## Independent verifier

```bash
.venv/bin/python \
  audit_runs/first_step_scalar_20260914_v5/analysis_source_v2/experiments/libero/verify_first_step_scalar_audit.py \
  --features /data/ckpt/FastWAM/audits/20260914_first_step_scalar_v5 \
  --previous-action-features /data/ckpt/FastWAM/audits/20260913_current_action_nstar_v1 \
  --labels audit_runs/followup_20260912_v1/analysis/C_per_state.csv \
  --analysis audit_runs/first_step_scalar_20260914_v5/analysis \
  --source audit_runs/first_step_scalar_20260914_v5/source
```

## Relevant tests

```bash
.venv/bin/python -m pytest -q \
  tests/test_first_step_scalar_audit.py \
  tests/test_current_action_nstar_audit.py \
  tests/test_feature_nstar_audit.py \
  tests/test_followup_refinement_audit.py
```
