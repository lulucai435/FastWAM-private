"""Save an explicitly synthetic CPU integration trace, never experiment results."""
import json
from pathlib import Path

import torch

from sweep import run_state_sweep
from test_sweep import SyntheticModel


def main():
    root = Path(__file__).resolve().parent
    epsilon = torch.randn((1, 32, 7), generator=torch.Generator().manual_seed(42), dtype=torch.float32)[0]
    previous = torch.arange(224).reshape(32, 7).float() / 100
    runs = []
    for shift in (5., 1.):
        model = SyntheticModel()
        result = run_state_sweep(model, previous_action=previous, epsilon=epsilon,
            conditioning=dict(prompt='SYNTHETIC CPU TEST', input_image=torch.zeros((1, 3, 16, 16)),
                              proprio=torch.zeros((1, 8))), sigma_shift=shift, compiled=False)
        runs.append(dict(sigma_shift=shift, observed_nfe=result['observed_nfe'],
            independent_model_counter=model.actual_calls, infer_calls=model.infer_ns,
            traces=result['traces']))
    artifact = dict(kind='SYNTHETIC_CPU_CONTRACT_TRACE_NOT_EXPERIMENT_RESULTS',
        scope='Actual model initialization/sampler AST and scheduler, synthetic denoiser; no weights, GPU or compilation',
        schedule_choice='Awaiting user confirmation; both options exercised only as CPU contract tests',
        runs=runs)
    (root / 'SYNTHETIC_CPU_TRACE.json').write_text(json.dumps(artifact, indent=2, allow_nan=False) + '\n')
    print('Synthetic trace saved: two test schedules, ten independent calls and 55 synthetic denoise calls each.')


if __name__ == '__main__':
    main()
