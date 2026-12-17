"""Native Motus joint inference, with separate wall and instrumented passes."""
import functools
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from job_support import ROOT, read, dump, sha


class Spans:
    def __init__(self):
        self.undo = []
        self.events = []

    def wrap(self, obj, name, label):
        original = getattr(obj, name)

        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            result = original(*args, **kwargs)
            end.record()
            self.events.append((label, start, end))
            return result

        setattr(obj, name, wrapped)
        self.undo.append((obj, name, original))

    def report(self):
        sums, counts = {}, {}
        for label, start, end in self.events:
            sums[label] = sums.get(label, 0.) + start.elapsed_time(end)
            counts[label] = counts.get(label, 0) + 1
        return {'cuda_span_ms': sums, 'calls': counts}

    def restore(self):
        for obj, name, original in reversed(self.undo):
            setattr(obj, name, original)


@torch.inference_mode()
def main():
    out = Path(sys.argv[1])
    assets = ROOT / 'assets'
    receipt = read(assets / 'READY.json')
    for name, digest in receipt['files'].items():
        assert sha(name) == digest, name
    print('MOTUS_ASSETS_VERIFIED', flush=True)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from deploy_policy import MotusPolicy
    from models.motus import Motus

    # Official loader silently accepts unmatched weights. Require complete loading
    # of this pinned public checkpoint, using mmap to avoid a second CPU copy.
    def strict_load(self, path, strict=True):
        ckpt = torch.load(Path(path) / 'mp_rank_00_model_states.pt', map_location='cpu',
                          mmap=True, weights_only=False)
        result = self.load_state_dict(ckpt['module'], strict=True)
        dump(out / 'checkpoint_load.json', dict(missing=list(result.missing_keys),
              unexpected=list(result.unexpected_keys), strict=True))
        return {}

    Motus.load_checkpoint = strict_load
    policy = MotusPolicy(checkpoint_path=str(assets / 'motus'),
                         config_path=str(ROOT / 'motus_source/inference/robotwin/Motus/utils/robotwin.yml'),
                         wan_path=str(assets / 'wan'), vlm_path=str(assets / 'qwen'),
                         device='cuda', log_dir=str(out / 'visualization'), task_name='profile')
    # Do not include optional image encoding/disk writes in policy inference timing.
    # Native video VAE decode is retained and measured independently below.
    policy._save_frame_grid = lambda *args, **kwargs: None
    model = policy.model
    dump(out / 'runtime.json', dict(config=vars(model.config),
          native_steps=policy.config_dict['model']['inference']['num_inference_timesteps'],
          torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
          source_commit='88f6fe30c62af033874b0a2e48ad1cbdaf12cfdf',
          image_source='Existing resized three-camera RoboTwin observations, converted to [0,1]',
          state_source='Raw observation.state from demonstration parquet; follows official policy raw-state input',
          optional_image_writes=False, native_video_decode=True, sr_measured=False,
          wall_scope='Official get_action including T5, VLM preprocessing, joint inference, native video decode and CPU action return; excludes observation setup, seed reset, loading, warmup and optional image writes'))
    assert model.config.action_chunk_size == 16  # pinned YAML: 8 frames x ratio 2
    records = read(ROOT / 'motus_inputs.json')
    inputs = []
    for record in records:
        assert sha(record['file']) == record['sha256']
        with np.load(record['file'], allow_pickle=False) as data:
            inputs.append((record['id'], str(data['instruction'].item()),
                           torch.from_numpy(data['image'].copy()).to('cuda'),
                           torch.from_numpy(data['raw_state'].copy()).to('cuda')))

    def prepare(item):
        state_id, instruction, frame, state = item
        torch.manual_seed(20261022 + state_id)
        torch.cuda.manual_seed_all(20261022 + state_id)
        policy.set_instruction(instruction)
        policy.obs_cache.clear()
        policy.action_cache.clear()
        policy.obs_cache.append(frame)
        policy.current_state = state
    def infer(item):
        prepare(item)
        actions = policy.get_action()
        assert actions.shape == (16, 14) and np.isfinite(actions).all()
        return actions

    expected = {}
    for item in inputs:
        expected[str(item[0])] = infer(item).copy()
        print('MOTUS_WARMUP_COMPLETE', item[0], flush=True)
    rows = []
    for rep in range(3):
        for item in inputs:
            prepare(item)
            torch.cuda.synchronize()
            start = time.perf_counter()
            actual = policy.get_action()
            torch.cuda.synchronize()
            elapsed = 1000 * (time.perf_counter() - start)
            delta = actual - expected[str(item[0])]
            rows.append(dict(state_id=item[0], repeat=rep, policy_wall_ms=elapsed,
                             repeat_max_abs=float(np.abs(delta).max())))
            assert np.allclose(actual, expected[str(item[0])], rtol=0., atol=1e-5)
            print('MOTUS_TIMED', rows[-1], flush=True)
    dump(out / 'wall.json', rows)
    np.savez(out / 'actions.npz', **expected)
    spans = Spans()
    # All spans are disjoint; joint attention stays a shared category, not video-only.
    for obj, attr, label in [
        (model.video_model, 'encode_video', 'vae_encode'),
        (model.video_model, 'decode_video', 'vae_decode'),
        (model.und_module, 'extract_und_features', 'vlm_and_adapter'),
        (model.video_module, 'process_joint_attention', 'shared_joint_attention'),
        (model.video_module, 'process_cross_attention', 'video_cross_attention'),
        (model.video_module, 'process_ffn', 'video_ffn'),
        (model.action_module, 'process_ffn', 'action_ffn'),
        (model.und_module, 'process_ffn', 'understanding_ffn'),
        (model.video_module, 'prepare_input', 'video_tokenize'),
        (model.video_module, 'apply_output_head', 'video_head'),
        (model.action_expert.decoder, 'forward', 'action_head'),
        (policy, '_preprocess_vlm_messages', 'vlm_input_preparation'),
    ]:
        spans.wrap(obj, attr, label)
    # Python special methods resolve on the class, so wrap T5 through a holder.
    class T5Holder:
        def __init__(self, fn): self.call = fn
        def __call__(self, *args, **kwargs): return self.call(*args, **kwargs)
    policy.t5_encoder = T5Holder(policy.t5_encoder)
    spans.wrap(policy.t5_encoder, 'call', 'text_encoder')
    coarse = []
    for item in inputs:
        spans.events = []
        actual = infer(item)
        torch.cuda.synchronize()
        row = dict(state_id=item[0], **spans.report())
        assert row['calls']['shared_joint_attention'] == 300
        assert row['calls']['video_ffn'] == 300
        assert row['calls']['action_ffn'] == 300
        assert row['calls']['vlm_and_adapter'] == 11
        assert np.allclose(actual, expected[str(item[0])], rtol=0., atol=1e-5)
        coarse.append(row)
    spans.restore()
    dump(out / 'coarse.json', coarse)
    dump(out / 'COMPLETE.json', dict(
        files={name: sha(out / name) for name in ('runtime.json', 'checkpoint_load.json', 'wall.json', 'coarse.json', 'actions.npz')},
        wall_samples=len(rows), coarse_samples=len(coarse),
        interpretation='Native joint-inference profile, no acceleration or SR claim. Shared attention is not attributed solely to video. CUDA spans are from a separate instrumented pass.'))
    print('MOTUS_PROFILE_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
