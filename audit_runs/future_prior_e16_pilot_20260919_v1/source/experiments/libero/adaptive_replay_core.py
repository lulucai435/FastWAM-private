"""Zero-training adaptive Euler integration and post-hoc dense-reference audit."""
from __future__ import annotations

import numpy as np

from local_integration_error_core import (
    ATOL,
    RTOL,
    convergence_diagnostic,
    euler_trajectories,
    estimate_error,
    wrms,
)

RHO_MAX = 4.0
REFERENCE_STEPS = (50, 100, 200)


def estimated_candidate(q, x_cur, v_prev, v_cur, sigma_prev, sigma_cur,
                        atol=ATOL, rtol=RTOL):
    """Evaluate a candidate using cached values only; never calls a field."""
    q = float(q)
    if q < 0 or q > sigma_cur + 1e-12:
        raise ValueError('Candidate length must lie in [0, sigma_cur]')
    if q == 0:
        trial = np.asarray(x_cur).copy()
        scale = atol + rtol * np.abs(trial)
        return trial, np.zeros_like(trial), scale, 0.0
    trial, tau_hat, scale = estimate_error(
        x_cur, v_prev, v_cur, sigma_prev, sigma_cur, -q, atol, rtol,
    )
    return trial, tau_hat, scale, wrms(tau_hat, scale)


def select_largest_connected_safe_step(
    x_cur,
    v_prev,
    v_cur,
    sigma_prev,
    sigma_cur,
    q_prev,
    rho_max=RHO_MAX,
    grid_points=257,
    bisection_iterations=60,
):
    """Largest accepted q in the safe interval connected to q=0.

    A dense arithmetic-only grid is also an explicit monotonicity sanity check.
    If the estimated error is non-monotonic, the first unsafe crossing ends the
    trusted interval; later safe pockets are deliberately ignored.
    """
    if not 0 < sigma_cur < sigma_prev <= 1 or q_prev <= 0 or rho_max <= 0:
        raise ValueError('Invalid adaptive anchor')
    q_max = min(float(sigma_cur), float(rho_max * q_prev))
    grid = np.linspace(0.0, q_max, int(grid_points), dtype=np.float64)
    errors = np.array([
        estimated_candidate(q, x_cur, v_prev, v_cur, sigma_prev, sigma_cur)[3]
        for q in grid
    ])
    monotonic_tolerance = 1e-10 * max(1.0, float(errors.max()))
    monotonic = bool(np.all(np.diff(errors) >= -monotonic_tolerance))
    unsafe = np.flatnonzero(errors > 1.0)
    if len(unsafe) == 0:
        q_selected = q_max
        selected_error = float(errors[-1])
        search_mode = 'cap-accepted' if monotonic else 'nonmonotonic-grid-accepted'
    else:
        first_unsafe = int(unsafe[0])
        low = float(grid[first_unsafe - 1]) if first_unsafe else 0.0
        high = float(grid[first_unsafe])
        assert estimated_candidate(low, x_cur, v_prev, v_cur, sigma_prev, sigma_cur)[3] <= 1.0
        for _ in range(int(bisection_iterations)):
            mid = (low + high) / 2.0
            error = estimated_candidate(mid, x_cur, v_prev, v_cur, sigma_prev, sigma_cur)[3]
            if error <= 1.0:
                low = mid
            else:
                high = mid
        q_selected = low
        selected_error = estimated_candidate(
            q_selected, x_cur, v_prev, v_cur, sigma_prev, sigma_cur,
        )[3]
        search_mode = 'monotonic-bisection' if monotonic else 'connected-safe-bisection'
    if q_selected <= 1e-12:
        raise RuntimeError('Adaptive controller made no numerical progress')
    if abs(q_selected - sigma_cur) <= 1e-12 and selected_error <= 1.0:
        q_selected = float(sigma_cur)
    return {
        'q_max': q_max,
        'q_selected': q_selected,
        'rho_selected': q_selected / q_prev,
        'estimated_error': selected_error,
        'rho_cap_hit': bool(abs(q_selected - q_max) <= 1e-9 * max(1.0, q_max)),
        'reaches_zero': bool(q_selected == sigma_cur),
        'monotonic': monotonic,
        'search_mode': search_mode,
        'grid_max_error': float(errors.max()),
        'estimator_candidate_evaluations': len(grid) + (0 if len(unsafe) == 0 else bisection_iterations + 2),
        'estimator_extra_nfe': 0,
    }


def run_adaptive_trajectory(field, noise, proper10_sigmas, first_velocity=None,
                            rho_max=RHO_MAX, max_steps=256):
    """Run one complete adaptive sigma trajectory; no dense reference is used."""
    sigmas10 = np.asarray(proper10_sigmas, dtype=np.float64)
    if sigmas10.shape != (11,) or sigmas10[0] != 1 or sigmas10[-1] != 0 or not np.all(np.diff(sigmas10) < 0):
        raise ValueError('Expected proper-10 schedule from sigma=1 to sigma=0')
    x = np.asarray(noise, dtype=np.float32).copy()
    if first_velocity is None:
        v = np.asarray(field(np.array([1.0]), x[None]))[0].copy()
    else:
        v = np.asarray(first_velocity, dtype=np.float32).copy()
    if v.shape != x.shape:
        raise ValueError('First velocity shape mismatch')
    nfe = 1
    states = [x.copy()]
    velocities = [v.copy()]
    trajectory_sigmas = [1.0]
    steps = []

    q_bootstrap = float(sigmas10[0] - sigmas10[1])
    x_next = x - q_bootstrap * v
    sigma_next = float(sigmas10[1])
    steps.append({
        'step_idx': 0, 'controller_step': False,
        'sigma_prev': 1.0, 'sigma_cur': sigma_next,
        'q_prev': None, 'q_selected': q_bootstrap, 'rho_selected': None,
        'q_max': q_bootstrap, 'estimated_error': None, 'rho_cap_hit': False,
        'reaches_zero': sigma_next == 0, 'monotonic': None,
        'search_mode': 'fixed10-bootstrap', 'grid_max_error': None,
        'estimator_candidate_evaluations': 0, 'estimator_extra_nfe': 0,
    })
    states.append(x_next.copy());trajectory_sigmas.append(sigma_next)
    if sigma_next == 0:
        return _adaptive_result(states, velocities, trajectory_sigmas, steps, nfe)

    v_next = np.asarray(field(np.array([sigma_next]), x_next[None]))[0].copy()
    nfe += 1;velocities.append(v_next.copy())
    sigma_prev, v_prev = 1.0, v
    sigma_cur, x_cur, v_cur, q_prev = sigma_next, x_next, v_next, q_bootstrap

    while sigma_cur > 0:
        if len(steps) >= max_steps:
            raise RuntimeError(f'Adaptive trajectory exceeded {max_steps} steps')
        selected = select_largest_connected_safe_step(
            x_cur, v_prev, v_cur, sigma_prev, sigma_cur, q_prev, rho_max=rho_max,
        )
        q = selected['q_selected']
        next_sigma = 0.0 if selected['reaches_zero'] else float(sigma_cur - q)
        next_x = x_cur - q * v_cur
        steps.append({
            'step_idx': len(steps), 'controller_step': True,
            'sigma_prev': sigma_cur, 'sigma_cur': next_sigma,
            'q_prev': q_prev, **selected,
        })
        states.append(next_x.copy());trajectory_sigmas.append(next_sigma)
        if next_sigma == 0:
            break
        next_v = np.asarray(field(np.array([next_sigma]), next_x[None]))[0].copy()
        nfe += 1;velocities.append(next_v.copy())
        sigma_prev, v_prev = sigma_cur, v_cur
        sigma_cur, x_cur, v_cur, q_prev = next_sigma, next_x, next_v, q
    return _adaptive_result(states, velocities, trajectory_sigmas, steps, nfe)


def _adaptive_result(states, velocities, sigmas, steps, nfe):
    result = {
        'sigma': np.asarray(sigmas, dtype=np.float64),
        'x': np.stack(states).astype(np.float32),
        'v': np.stack(velocities).astype(np.float32),
        'steps': steps,
        'adaptive_nfe': int(nfe),
        'num_adaptive_steps': len(steps),
        'estimator_extra_nfe': 0,
    }
    assert result['sigma'][0] == 1 and result['sigma'][-1] == 0
    assert len(result['x']) == len(result['sigma']) == len(result['v']) + 1
    assert result['adaptive_nfe'] == result['num_adaptive_steps']
    return result


def integrate_fixed_schedule(field, noise, sigmas, first_velocity):
    sigmas = np.asarray(sigmas, dtype=np.float64)
    x = np.asarray(noise, dtype=np.float32).copy();states = [x.copy()];velocities = []
    for index in range(len(sigmas) - 1):
        velocity = (np.asarray(first_velocity, dtype=np.float32).copy() if index == 0 else
                    np.asarray(field(sigmas[index:index + 1], x[None]))[0].copy())
        velocities.append(velocity);x = x + (sigmas[index + 1] - sigmas[index]) * velocity
        states.append(x.copy())
    return {'sigma': sigmas, 'x': np.stack(states), 'v': np.stack(velocities), 'nfe': len(velocities)}


def endpoint_diagnostics(candidate, reference, atol=ATOL, rtol=RTOL):
    candidate = np.asarray(candidate);reference = np.asarray(reference)
    scale = atol + rtol * np.maximum(np.abs(candidate), np.abs(reference))
    difference = candidate - reference
    result = {'wrms': wrms(difference, scale),
              'rmse': float(np.sqrt(np.mean(np.asarray(difference, dtype=np.float64) ** 2)))}
    if candidate.shape[-1] == 7:
        result['arm_wrms'] = wrms(difference[..., :6], scale[..., :6])
        result['gripper_wrms'] = wrms(difference[..., 6:], scale[..., 6:])
    return result


def audit_adaptive_trajectory(field, noise, first_velocity, adaptive, fixed10):
    """Post-hoc references for frozen accepted steps; never changes the path."""
    starts = [np.asarray(noise, dtype=np.float32).copy()]
    start_sigmas = [1.0];end_sigmas = [0.0]
    initial_velocities = [np.asarray(first_velocity, dtype=np.float32).copy()]
    for index in range(adaptive['num_adaptive_steps']):
        starts.append(adaptive['x'][index].copy())
        start_sigmas.append(float(adaptive['sigma'][index]))
        end_sigmas.append(float(adaptive['sigma'][index + 1]))
        initial_velocities.append(adaptive['v'][index].copy())
    starts = np.stack(starts);initial_velocities = np.stack(initial_velocities)
    before = getattr(field, 'network_calls', None)
    references = {
        n: euler_trajectories(field, starts, start_sigmas, end_sigmas, n, initial_velocities)
        for n in REFERENCE_STEPS
    }
    after = getattr(field, 'network_calls', None)
    audit_network_calls = None if before is None or after is None else after - before
    endpoint_reference = references[200]['x'][-1, 0]
    step_rows = []
    for index, selected in enumerate(adaptive['steps']):
        start = adaptive['x'][index];velocity = adaptive['v'][index]
        q = float(selected['q_selected']);trial = start - q * velocity
        scale = ATOL + RTOL * np.maximum(np.abs(start), np.abs(trial))
        true_difference = trial - references[200]['x'][-1, index + 1]
        row = dict(selected)
        row.update({
            'true_error': wrms(true_difference, scale),
            'arm_true_error': wrms(true_difference[..., :6], scale[..., :6]),
            'gripper_true_error': wrms(true_difference[..., 6:], scale[..., 6:]),
        })
        if selected['controller_step']:
            _, tau_hat, estimator_scale, estimated = estimated_candidate(
                q, start, adaptive['v'][index - 1], velocity,
                float(adaptive['sigma'][index - 1]), float(adaptive['sigma'][index]),
            )
            np.testing.assert_allclose(estimator_scale, scale, rtol=0, atol=0)
            row.update({
                'estimated_error': estimated,
                'arm_est_error': wrms(tau_hat[..., :6], scale[..., :6]),
                'gripper_est_error': wrms(tau_hat[..., 6:], scale[..., 6:]),
                'false_accept': bool(estimated <= 1 and row['true_error'] > 1),
            })
        else:
            row.update({'estimated_error': None, 'arm_est_error': None,
                        'gripper_est_error': None, 'false_accept': False})
        convergence = convergence_diagnostic(
            trial, scale, *[references[n]['x'][-1, index + 1] for n in REFERENCE_STEPS],
        )
        row.update(convergence);step_rows.append(row)
    adaptive_endpoint = adaptive['x'][-1];fixed_endpoint = fixed10['x'][-1]
    endpoint = {
        **{f'adaptive_vs_dense_{key}': value for key, value in endpoint_diagnostics(adaptive_endpoint, endpoint_reference).items()},
        **{f'fixed10_vs_dense_{key}': value for key, value in endpoint_diagnostics(fixed_endpoint, endpoint_reference).items()},
        **{f'adaptive_vs_fixed10_{key}': value for key, value in endpoint_diagnostics(adaptive_endpoint, fixed_endpoint).items()},
    }
    endpoint_trial = adaptive_endpoint
    endpoint_scale = ATOL + RTOL * np.maximum(np.abs(adaptive_endpoint), np.abs(endpoint_reference))
    endpoint.update({f'ref_{key}': value for key, value in convergence_diagnostic(
        endpoint_trial, endpoint_scale, *[references[n]['x'][-1, 0] for n in REFERENCE_STEPS],
    ).items()})
    return {
        'steps': step_rows,
        'references': references,
        'endpoint': endpoint,
        'audit_network_calls': audit_network_calls,
        'audit_logical_nfe': int((len(starts)) * sum(n - 1 for n in REFERENCE_STEPS)),
        'reference_branches': len(starts),
    }
