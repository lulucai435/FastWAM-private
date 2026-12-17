"""Independent candidate execution and observation; no implicit schedule choice.

This does not allocate resources, load weights or launch jobs. The caller must
explicitly select sigma_shift and, for compiled execution, warm up the model.
"""
import hashlib

import numpy as np
import torch

from definitions import NS, action_errors, prior_initialization


def tensor_hash(value):
    value = value.detach().cpu().contiguous()
    digest = hashlib.sha256(str((tuple(value.shape), value.dtype)).encode())
    digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def conditioning_signature(conditioning):
    return {key: tensor_hash(value) if torch.is_tensor(value) else value
            for key, value in conditioning.items()}


class ObserveDenoise:
    """Count calls outside the existing eager/compiled Action-DiT callable.

    No extra model call and no network implementation replacement. Capture the
    first actual latent and each actual timestep, copying before graph reuse.
    The wrapper is removed even when inference raises.
    """
    def __init__(self, model, compiled):
        self.model = model
        self.name = '_denoise_action_with_video_cache' + ('_compiled' if compiled else '')
        if not hasattr(model, self.name):
            raise ValueError('Compiled callable must be warmed up before the measured sweep')
        self.original = getattr(model, self.name)
        self.was_instance_attribute = self.name in vars(model)
        self.timesteps = []
        self.first_latent = None
        self.dtype = None

    def call(self, **kwargs):
        self.timesteps.append(kwargs['timestep_action'].detach().cpu().float().clone())
        if self.first_latent is None:
            self.first_latent = kwargs['latents_action'].detach().cpu().float().clone()
            self.dtype = kwargs['latents_action'].dtype
        return self.original(**kwargs)

    def __enter__(self):
        setattr(self.model, self.name, self.call)
        return self

    def __exit__(self, *exc):
        if self.was_instance_attribute:
            setattr(self.model, self.name, self.original)
        else:
            delattr(self.model, self.name)


@torch.no_grad()
def run_state_sweep(model, *, previous_action, epsilon, conditioning, sigma_shift, compiled):
    """Run ten independent candidates; N10 is the only fresh reference run.

    sigma_shift is mandatory, not a user decision inferred by this helper.
    The initialization coordinate is always actual start_sigma=N/10.
    No prior numerical replay-action or KV equality gate is introduced.
    """
    if sigma_shift not in (1., 5.):
        raise ValueError('Explicit supported schedule choice must be 1 or 5')
    allowed = {'prompt', 'input_image', 'proprio', 'context', 'context_mask', 'tiled'}
    if set(conditioning) - allowed or 'input_image' not in conditioning:
        raise ValueError('Conditioning cannot override sampler controls or add future-noise inputs')
    previous = torch.as_tensor(previous_action, dtype=torch.float32, device='cpu').clone()
    epsilon = torch.as_tensor(epsilon, dtype=torch.float32, device='cpu').clone()
    # Independent NumPy validation of shape/finite values; also supplies the oracle initialization.
    prior_initialization(previous.numpy(), epsilon.numpy(), 10)
    expected_noise = torch.randn((1, 32, 7), generator=torch.Generator().manual_seed(42),
                                dtype=torch.float32)[0]
    torch.testing.assert_close(epsilon, expected_noise, rtol=0, atol=0)
    prior = torch.zeros_like(previous)
    prior[:16] = previous[16:]
    mask = torch.arange(32) < 16
    signature = conditioning_signature(conditioning)
    actions, initial_states, first_inputs, traces = [], [], [], []
    for n in NS:
        # Use the legacy fresh branch for N10. Candidates cannot receive a prior candidate's output.
        kwargs = dict(conditioning, action_horizon=32, num_inference_steps=n,
                      sigma_shift=float(sigma_shift), seed=42, rand_device='cpu',
                      compile_action_infer=compiled, initial_noise=epsilon.clone(),
                      start_sigma=n/10., return_sampling_metadata=True)
        if n < 10:
            kwargs.update(action_prior=prior.clone(), action_prior_mask=mask.clone())
        with ObserveDenoise(model, compiled) as observed:
            result = model.infer_action(**kwargs)
        metadata = result['sampling']
        actual_nfe = len(observed.timesteps)
        if actual_nfe != n or metadata['actual_nfe'] != n or metadata['requested_nfe'] != n:
            raise AssertionError(f'N={n}: observed {actual_nfe} calls, metadata={metadata["actual_nfe"]}')
        if metadata['start_sigma'] != n/10.:
            raise AssertionError('Candidate starts at the wrong sigma')
        if conditioning_signature(conditioning) != signature:
            raise AssertionError('Inference mutated shared conditioning')
        torch.testing.assert_close(metadata['initial_noise'], epsilon, rtol=0, atol=0)
        expected = torch.from_numpy(prior_initialization(previous.numpy(), epsilon.numpy(), n))
        torch.testing.assert_close(metadata['initial_flow_state'], expected, rtol=0, atol=0)
        cast_expected = expected.to(observed.dtype).float().unsqueeze(0)
        torch.testing.assert_close(observed.first_latent, cast_expected, rtol=0, atol=0)
        actual_t = torch.cat(observed.timesteps)
        reported_t = metadata['timesteps'].detach().cpu().float()
        deltas = metadata['deltas'].detach().cpu().float()
        torch.testing.assert_close(actual_t, reported_t, rtol=0, atol=0)
        if actual_t.shape != (n,) or deltas.shape != (n,):
            raise AssertionError('Incorrect schedule length')
        if not torch.isfinite(actual_t).all() or not torch.isfinite(deltas).all():
            raise AssertionError('Nonfinite schedule')
        if not torch.all(deltas < 0) or not torch.all(actual_t[:-1] > actual_t[1:]):
            raise AssertionError('Schedule must move toward zero')
        # Check the selected constructor, not merely agreement of two traces
        # emitted by the candidate. This makes no additional network call.
        expected_t, expected_delta = model.infer_action_scheduler.build_inference_schedule(
            n, device=model.device, dtype=observed.dtype, shift_override=float(sigma_shift),
            start_sigma=n/10.)
        torch.testing.assert_close(actual_t, expected_t.detach().cpu().float(), rtol=0, atol=0)
        torch.testing.assert_close(deltas, expected_delta.detach().cpu().float(), rtol=0, atol=0)
        # Independent mathematical nodes; separate these ideal nodes from
        # quantized runtime t/delta. BF16 deltas need not sum to exactly -u.
        start_u = (n/10.) / (sigma_shift - (sigma_shift - 1.) * (n/10.))
        unshifted = np.linspace(start_u, 0., n+1, dtype=np.float64)
        ideal_sigma = sigma_shift * unshifted / (1. + (sigma_shift-1.) * unshifted)
        action = result['action'].detach().cpu().float().clone()
        if action.shape != (32, 7) or not torch.isfinite(action).all():
            raise AssertionError('Invalid normalized action result')
        actions.append(action.numpy())
        initial_states.append(metadata['initial_flow_state'].detach().cpu().float().clone().numpy())
        first_inputs.append(observed.first_latent[0].numpy())
        traces.append(dict(N=n, start_sigma=n/10., sigma_shift=float(sigma_shift),
            observed_nfe=actual_nfe, metadata_nfe=int(metadata['actual_nfe']),
            dtype=str(observed.dtype), timesteps=actual_t.tolist(), deltas=deltas.tolist(),
            ideal_sigma_nodes=ideal_sigma.tolist(),
            num_train_timesteps=int(model.infer_action_scheduler.num_train_timesteps),
            effective_delta_sum=float(deltas.double().sum()),
            conditioning_signature=signature, initial_noise_sha256=tensor_hash(epsilon)))
    actions = np.stack(actions)
    return dict(actions=actions, errors=action_errors(actions), initial_states=np.stack(initial_states),
                first_network_inputs=np.stack(first_inputs), epsilon=epsilon.numpy(), traces=traces,
                observed_nfe=sum(t['observed_nfe'] for t in traces))
