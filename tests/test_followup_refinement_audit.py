from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/libero"))
from followup_refinement_audit import matched_states, shuffled_donors, validate_matched_predictions


def fake_episodes():
    return [dict(suite_name=suite, task_id=task, episode_id=episode, action_horizon=32,
                 replans=[dict(control_chunk_index=chunk, num_actions_executed=10, oracle={"present": True},
                               baseline={"normalized_action": np.full((32, 7), 100 * episode + chunk).tolist()})
                          for chunk in range(8)])
            for suite in ("suite_a", "suite_b") for task in (0, 1) for episode in range(3)]


def test_donors_preserve_marginals_without_temporal_alignment():
    states = matched_states(fake_episodes())
    donors = shuffled_donors(states)
    assert len(states) == 84
    assert set(donors) == {s["state_id"] for s in donors.values()}
    assert {key: value["state_id"] for key, value in donors.items()} == {
        key: value["state_id"] for key, value in shuffled_donors(states).items()}
    for state in states:
        donor = donors[state["state_id"]]
        assert donor["episode"]["suite_name"] == state["episode"]["suite_name"]
        assert donor["episode"]["task_id"] == state["episode"]["task_id"]
        assert donor["episode"]["episode_id"] != state["episode"]["episode_id"]
        assert donor["current"]["control_chunk_index"] != state["current"]["control_chunk_index"]
        assert donor["overlap"] == state["overlap"] == 22
        assert torch.count_nonzero(donor["prior"][22:]) == 0


def test_no_valid_donor_does_not_silently_reuse_true_tail():
    states = matched_states(fake_episodes()[:1])
    with pytest.raises(ValueError, match="Cannot construct"):
        shuffled_donors(states)


def test_matched_validator_detects_schedule_and_content_mismatch():
    noise = np.ones((1, 32, 7), dtype=np.float32)
    priors = dict(true=np.ones((32, 7), dtype=np.float32), shuffled=np.full((32, 7), 2, dtype=np.float32), zero=np.zeros((32, 7), dtype=np.float32))
    records = {kind: dict(normalized_action=prior.tolist(), sampling=dict(
        requested_nfe=2, actual_nfe=2, start_sigma=0.75,
        initial_noise=noise.tolist(), initial_flow_state=(0.25 * prior + 0.75 * noise).tolist(),
        timesteps=[750, 500], deltas=[-0.25, -0.5])) for kind, prior in priors.items()}
    validate_matched_predictions(records, priors, noise, 2)
    bad = deepcopy(records)
    bad["zero"]["sampling"]["deltas"] = [-0.2, -0.55]
    with pytest.raises(AssertionError, match="Timestep"):
        validate_matched_predictions(bad, priors, noise, 2)
    bad = deepcopy(records)
    bad["true"]["sampling"]["initial_flow_state"] = noise.tolist()
    bad["true"]["sampling"]["initial_flow_state"][0][0][0] += 0.1
    with pytest.raises(AssertionError):
        validate_matched_predictions(bad, priors, noise, 2)


def test_b_summary_uses_only_fixed_sigma_and_pairs_by_state():
    from analyze_followup_refinement_audit import b_states, b_summary
    rows = []
    for task, cold_error, warm_error in ((0, 0.04, 0.02), (1, 0.02, 0.03)):
        for chunk in (0, 1):
            common = dict(episode=f"suite_a/task{task}/ep0", suite_name="suite_a", task_id=task,
                          episode_id=0, success=True, control_chunk_index=chunk, env_step=10 * chunk, overlap=22)
            for nfe in (2, 4):
                rows.append(dict(**common, kind="cold", start_sigma=1.0, requested_nfe=nfe, overlap_rmse=cold_error, full_rmse=cold_error))
                if chunk:
                    rows.append(dict(**common, kind="warm", start_sigma=0.75, requested_nfe=nfe, overlap_rmse=warm_error, full_rmse=warm_error))
                    rows.append(dict(**common, kind="warm", start_sigma=0.5, requested_nfe=nfe, overlap_rmse=0, full_rmse=0))
    paired = b_states(rows)
    assert len(paired) == 4
    summary = [row for row in b_summary(paired) if row["scope"] == "global"]
    assert all(row["states"] == 2 and row["win_rate"] == 0.5 for row in summary)
    assert all(row["cold_overlap_mean"] == pytest.approx(0.03) for row in summary)
    assert all(row["warm_overlap_mean"] == pytest.approx(0.025) for row in summary)


def test_c_preserves_pilot_tolerances_and_strict_threshold():
    from analyze_followup_refinement_audit import c_states, c_summary
    rows = [dict(episode="suite/task0/ep0", suite_name="suite", task_id=0, episode_id=0,
                 control_chunk_index=0, kind="cold", actual_nfe=nfe, full_rmse=value)
            for nfe, value in ((1, 0.05), (2, 0.02), (4, 0.01), (8, 0.005), (10, 0.0))]
    stars = c_states(rows)
    assert {r["tolerance"]: r["required_nfe"] for r in stars} == {0.005: 10, 0.01: 8, 0.02: 4, 0.05: 2}
    assert len(c_summary(stars)) == 12


def test_macro_summary_does_not_weight_by_state_count():
    from analyze_followup_refinement_audit import macro_summary
    rows = [dict(scope="task", nfe=2, states=100, error=0.0), dict(scope="task", nfe=2, states=1, error=1.0)]
    assert macro_summary(rows, ("error",), ("nfe",)) == [dict(nfe=2, tasks=2, error=0.5)]
