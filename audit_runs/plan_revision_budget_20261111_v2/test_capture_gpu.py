"""Regression for both CUDA Graph readouts, without loading the6B model."""
from types import SimpleNamespace
import torch
from common import ROOT, write
from legacy_runtime import GraphLoop
from revision_router import base_readout, action_summary, make_revision_readout


@torch.inference_mode()
def main():
    assert torch.cuda.is_available()
    torch.manual_seed(42)
    shape = (1, 32, 1024)
    payload = tuple(tuple(torch.randn(shape, device='cuda', dtype=torch.bfloat16) for _ in range(3)) for _ in range(4))
    payload += (torch.randn((1, 32, 14), device='cuda', dtype=torch.float32),)
    compiled = torch.compile(base_readout, fullgraph=True, dynamic=False, options={'triton.cudagraphs':False})
    graph = GraphLoop(compiled)
    torch.testing.assert_close(graph(payload), compiled(payload), rtol=0, atol=0)
    graph.allow_capture = False
    changed = tuple(tuple(x + .1 for x in group) for group in payload[:4]) + (payload[4] + .1,)
    torch.testing.assert_close(graph(changed), compiled(changed), rtol=0, atol=0)
    action = torch.randn((1, 32, 14), device='cuda')
    a = action[0, :8]; arms = [i for i in range(14) if i not in (6, 13)]
    reference = torch.stack((a.square().mean().sqrt(), a.square().mean(-1).sqrt().max(),
                            a[:, [6,13]].abs().max(), a[:, arms].square().mean(-1).sqrt().max()))
    torch.testing.assert_close(action_summary(action), reference, rtol=0, atol=0)
    summary_graph = GraphLoop(action_summary)
    torch.testing.assert_close(summary_graph(action), reference, rtol=0, atol=0)
    head = torch.nn.Linear(1024, 14).to('cuda', torch.bfloat16)
    model = SimpleNamespace(action_expert=SimpleNamespace(post=head), infer_action_scheduler=SimpleNamespace(num_train_timesteps=1000))
    readout = make_revision_readout(model); revision_graph = GraphLoop(readout)
    args = (torch.randn(shape, device='cuda', dtype=torch.bfloat16),
            tuple(torch.randn(shape, device='cuda', dtype=torch.bfloat16) for _ in range(27)),
            torch.randn((1,32,14),device='cuda',dtype=torch.bfloat16),
            torch.tensor(900.,device='cuda',dtype=torch.bfloat16), action)
    torch.testing.assert_close(revision_graph(*args), readout(*args), rtol=0, atol=0)
    revision_graph.allow_capture = False
    next_args = (*args[:-1], action + .2)
    torch.testing.assert_close(revision_graph(*next_args), readout(*next_args), rtol=0, atol=0)
    torch.cuda.synchronize()
    write(ROOT/'GPU_CAPTURE_VALIDATION.json',dict(passed=True,baseline_compiled_capture_and_replay_exact=True,
        slice_summary_matches_original_indexing=True,revision_capture_and_replay_exact=True,
        device=torch.cuda.get_device_name(0),torch=torch.__version__))
    print('CUDA_CAPTURE_REGRESSION_PASSED',flush=True)


if __name__=='__main__':main()
