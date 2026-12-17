# Token dispersion calibration submission

- Job: `pt-hly4pbdf`; display name: `fastwam-dispersion-calibration-0915-v1`.
- Submitted: 2026-09-15 15:21:28 +08; started: 15:21:34 +08.
- Profile/workspace: `loop` / `share-space-01e`.
- Pool/specification: `computing-cluster-01e-02` / `N6lS.Iu.I10.1`; one worker.
- Scheduling: Spot, NORMAL, automatic retries 0, command timeout 7200 seconds.
- Image: `registry.cn-sh-01.sensecore.cn/ccr-zhicheng-01/llc-dyvla-v2:dynamic-vla-20260829175506`.
- AFS: `01995896-d54c-7816-90b3-0ce73bce9936`, subdirectory `/L202500128`, container mount `/data`, resolved `PV_AFS`.
- Frozen source: `/data/code/FastWAM/audit_runs/token_dispersion_calibration_20260915_v1/source`.
- Base commit: `7faa71108368fbb3b6885649f112af607427a2d4`.
- Manifest: 144 files; content SHA256 `923ddbbc001ccd7ce938487acd655531a7868509b8ffd9f98837504185d83aa0`.
- Output: `/data/ckpt/FastWAM/audits/20260915_token_dispersion_calibration_v1`.
- Observed hardware: one NVIDIA H100 80GB HBM3, 81559 MiB; PyTorch 2.7.1+cu128 CUDA initialization passed.
- Scope: first-forward replay only, 550 existing oracle-visited states; no new oracle sweep, environment rollouts, or training.

## Resolved command

```bash
timeout 7200 env FASTWAM_PROJECT_ROOT=/data/code/FastWAM/audit_runs/token_dispersion_calibration_20260915_v1/source FASTWAM_SOURCE_COMMIT=7faa71108368fbb3b6885649f112af607427a2d4 FASTWAM_CALIBRATION_OUTPUT=/data/ckpt/FastWAM/audits/20260915_token_dispersion_calibration_v1 bash /data/code/FastWAM/audit_runs/token_dispersion_calibration_20260915_v1/source/scripts/run_token_dispersion_calibration.sh
```

Final status: SUCCEEDED, completed 2026-09-15 15:32:37 +08 (11 minutes 3 seconds after start). All 550 states extracted; 18 tables and six splits verified. Final interpretation: [FINAL_REPORT.md](FINAL_REPORT.md).
