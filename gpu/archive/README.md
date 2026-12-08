# Archived GPU prototypes

Hand-written eight-schools GPU kernels and the scripts that drove them, from the first GPU
experiments (#56, #57, #59). `pytensor_mojo.gpu_chains` replaces them: it generates the
device logp and gradient, and the many-chain HMC sampler, from any supported PyMC model.

They are kept for the record only. Nothing builds or tests them any more, and their paths
assume they still sit in `gpu/`, so they do not run from here unchanged.

| File | What it was |
|---|---|
| `eight_schools_gpu.mojo` | batched eight-schools logp and gradient, one GPU thread per point |
| `es8_gpu_capi.mojo` | the same kernel behind a C ABI, with one GPU context reused across calls |
| `run_gpu_check.py` | ran both against the 64-bit CPU kernel (`GpuBatch`, `cpu_ref`, `run`) |
| `es8_hmc_gpu.mojo` | many-chain HMC for eight schools, one GPU thread per chain |
| `many_chain_hmc.py` | drove `es8_hmc_gpu.mojo` and returned the draws |

Logs from these files, on an NVIDIA L4:

- `bench/gcp/gpu-l4/float32.log` and `float64.log`: `run_gpu_check.py`
- `bench/gcp/gpu-l4/paths/many_chain_hmc.log`: `many_chain_hmc.py`
- `bench/gcp/gpu-l4/paths/batch_roundtrip.log`: per-call timings of the C-ABI library
  (`es8_gpu_capi.mojo` through `GpuBatch`)
