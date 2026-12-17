# v3 preflight failure

- Job: `pt-3z0qk28j`
- Hardware/CUDA/source integrity gates: passed
- Frozen source content SHA-256: `8ced9cca69dae7cb045648b095919498d4787113065d898a77077cd4becd2ab7`
- Failure: first preflight state's NFE10 replay RMSE was `0.001907026`, above the unchanged `0.001` gate
- State: `libero_10_task00_episode000_chunk0000`

Root cause: v3 performed the RMS and token-dispersion reductions inside the compiled Action graph. Although observational, the additional in-graph reduction consumers changed compiled numerical behavior enough to miss the strict replay gate. No feature artifact was committed and the gate was not relaxed.

Resolution: v4 keeps the normal per-layer mean computations in the compiled graph and additionally exposes only the five predeclared hidden tensors. The wrapper reduces them immediately after that same first call and does not retain or write token tensors. No additional Action-DiT forward is introduced.
