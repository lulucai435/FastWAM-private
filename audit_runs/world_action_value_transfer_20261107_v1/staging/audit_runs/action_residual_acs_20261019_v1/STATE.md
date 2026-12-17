# Execution state: COMPLETE / PASS

Job pt-698g3vgm is SUCCEEDED. The approved residual-error audit + offline
whole-block ACS plan is complete. FINISHED.json, VERIFICATION.json, all stage
exit codes, sealed schedules/selection, saved benchmark actions and raw timings
have been checked. No INCOMPLETE marker or missing required method exists.

Final attempt: attempts/recovery_20261020_32722aac-a8ab-40cf-9874-f95bee8e6f4c/.
Final report: /data/code/FastWAM/audit_runs/action_residual_acs_20261019_v1/attempts/recovery_20261020_32722aac-a8ab-40cf-9874-f95bee8e6f4c/REPORT.md.
Independent completion check: job_reviews/pt-698g3vgm_final_verification.json.

Coverage: 108 Full diagnostic states (36 calibration, 36 validation, 36 test),
432 validation action-error comparisons, 10 measured method/split groups,
1,800 wall measurements and 720 separate coarse measurements on one H100.

Frozen candidate: Global ACS, nominal eligible skip 50% (135/300 total block
calls skipped). Selected on validation, then passed all preregistered gates on
held-out test. Validation wall reduction vs Compile+Graph Full: 11.24%; test:
21.20%. Test wall: Full 103.608 ms, Fixed50 83.483 ms, Global50 81.643 ms.
Test mean action RMSE relative to Eager Full: Full Compile+Graph 0.0036303,
Fixed50 0.0978469, Global50 0.0039834. Global50 RMSE is 95.93% lower than Fixed50.
Global25 did not meet the validation wall-speed gate and was not selected.

These are offline action-deviation and inference-performance findings on reused
historical inputs, not closed-loop task success, BUA, or cross-WAM validation.
The latter remain outside this completed plan. No additional job was submitted.

Historical failures and recoveries remain under failure_review/, recovery_20261020/
and race_20261020/. The OR controller completed earlier and is no longer polling.
