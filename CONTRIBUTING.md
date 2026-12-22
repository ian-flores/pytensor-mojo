# Contributing

Thanks for your interest. This is an experimental research prototype; issues and pull requests
are welcome, especially new ops, models that fail to compile, and accuracy reports.

## Development setup

Requirements: macOS on Apple Silicon or Linux (x86-64 or ARM64), [pixi](https://pixi.sh) and
a Rust toolchain.

```bash
pixi install
pixi run build            # baseline Mojo kernels
pixi run build-sampler    # Rust nuts-rs driver
pixi run test -n auto     # full pytest suite, in parallel (see below)
pixi run test-rust        # cargo fmt --check, clippy -D warnings, cargo test
pixi run -e docs docs-serve 8000          # documentation site on 127.0.0.1:8000
```

For Python lint checks, run `ruff check .` at the repository root. The baseline
uses Ruff 0.17.6. Run `uvx ruff@0.17.6 check .` to use that version directly.

On GitHub's CI runners the Python suite with `-n auto` takes about 15 minutes on macOS arm64
and Linux arm64 and 20 to 35 minutes on Linux x86-64. Compiled models are cached, so later
runs on the same machine are faster.

## Rules

- **Correctness first.** Generated logp and gradient must match PyMC's `compile_logp` /
  `compile_dlogp` at **rtol 1e-10** on at least 20 random points. Loosen a tolerance only with
  a written justification next to it in the test.
- **Evidence for claims.** Speed claims need a benchmark from `bench/` with the median of 5
  runs. Accuracy claims need a test against a high-precision or correctly rounded reference.
- **Comments.** No non-ASCII characters in code comments.
- **Rust checks.** `cargo fmt` and `cargo clippy -- -D warnings` must pass.
- **Generated docs.** After changing ops, the census or benchmark results, run
  `pixi run docs-assets`. `tests/test_docs_generated.py` fails on stale tables.

## Testing the GPU paths

There are three levels. The first two need no GPU and run in CI.

**Compile only, on any machine.** `pixi run gpu-compile-check` (`tests/test_gpu_compile.py`,
also part of `pixi run test` and CI) builds the GPU libraries of the benchmark models for an
NVIDIA L4 (`sm_89`), in 32-bit and 64-bit, for the large-data and the many-chain paths, and
checks that the result holds NVIDIA code. No GPU is needed and nothing is run. It catches Mojo
code that does not compile for NVIDIA, such as a `std.math` function with no 64-bit NVIDIA
version (`DType.float64 is not supported for cos on NVIDIA GPU`), which a Mac cannot otherwise
show because Apple GPUs have no 64-bit. It does not catch wrong results, accuracy, speed,
crashes or hangs on the device, or anything decided at run time. To build any GPU library for
another architecture, set `PYTENSOR_MOJO_GPU_TARGET` (for example `sm_80`); such a library is
cached under a different name than the native one and cannot run on the machine that built it.

**Kernel logic on the CPU target, on any machine.** The GPU builders take `target="cpu"`
(`gpucodegen.build_gpu_library` and `compile_model_gpu`, `gpu_chains.build_chain_library` and
`compile_model_chains`; for testing only, not an option of `sample()`). Every kernel is
generated once, as a body that takes the block and thread index as arguments, with one wrapper
per target: on the GPU target the wrapper reads the GPU's indices and is launched on the device;
on the CPU target a plain loop over every block and thread calls the same body, and the device
context and buffers are stand-ins on host memory (copies are memcpy, synchronize does nothing).
The library has the same C functions, so `GpuModel` and `ChainModel` load it unchanged, and it
needs only `mojo`. The test cases with `float64-cpu_target` in their id
(`tests/test_gpu_codegen.py`, `tests/test_gpu_chains.py`, `tests/test_gpu_roundtrip.py`), and
`tests/test_gpu_cpu_target.py`, run this way in 64-bit and compare with the CPU kernels, so the
64-bit kernel logic (row layout, group lookups and scatter-adds, stored rows, device
reductions, the HMC transition) is checked on a Mac and in CI. Cases with `gpu` in their id ran
on a GPU. `PYTENSOR_MOJO_GPU_TARGET` does not apply to the CPU target: it is built for this
machine's CPU and cached under its own name. A kernel with a barrier, shared memory, atomics or
warp operations, which a loop over the threads one after another cannot run as the GPU does, is
refused for the CPU target with `NotImplementedError`; no kernel has one today.

The CPU target does not exercise device buffers, copies between host and device, driver calls,
launch limits, or asynchrony: a GPU call is asynchronous and the CPU target is synchronous, so a
buffer freed or reused while the GPU still reads it is invisible there. Nor does it check the
device's math: the GPU's `exp` and `log` differ from the host's, so 32-bit results on the CPU
target are not bit-identical to an Apple GPU's for kernels that call them. And it says nothing
about speed.

**Real GPU.** The GPU tests below run the kernels on the device and compare them with the CPU
kernels. They are the only check of device results and accuracy (NVIDIA's math differs from
the host's), speed, crossover points, races, asynchrony and device limits, and are needed
before a release.

## Running the GPU tests on Google Cloud

The GPU tests (`tests/test_gpu.py`, `tests/test_gpu_codegen.py`, `tests/test_gpu_chains.py`,
`tests/test_gpu_roundtrip.py`; not `tests/test_gpu_compile.py` or `tests/test_gpu_cpu_target.py`,
nor the `float64-cpu_target` cases, which need no GPU) are skipped where
`mojo run gpu/vec_add.mojo` fails, so CI never runs them. On a Mac they run in 32-bit on the
Apple GPU. For 64-bit, use an NVIDIA GPU; this is how they were run on an L4
(see [Which GPUs work](https://ian-flores.github.io/pytensor-mojo/gpu/#which-gpus-work)):

1. Create a VM with machine type `g2-standard-8` (one NVIDIA L4) and a boot disk from the
   deep-learning image family `common-cu129-ubuntu-2404-nvidia-580`. L4 and T4 GPUs are often
   out of stock; try other zones (an L4 was found in `asia-northeast3-a`). Check that
   `nvidia-smi` lists the GPU. A V100 does not work (Mojo 1.2 rejects it), and Pascal cards
   (P4, P100) need `linux-modules-nvidia-580-server-gcp` installed and the `nvidia` module
   reloaded, because the image's open kernel driver does not support them.
2. Install pixi and Rust, clone the repository, then:

   ```bash
   pixi install
   pixi run build
   pixi run build-sampler
   pixi run mojo run gpu/vec_add.mojo     # should report "mismatches: 0 of 1048576"
   pixi run pytest tests/test_gpu.py tests/test_gpu_codegen.py tests/test_gpu_chains.py tests/test_gpu_roundtrip.py
   ```

   On Linux the tests run both precisions (92 passed on the L4, in about 20 minutes).
3. Optional: `pixi run python gpu/math_survey.py --float64 --json out.json` repeats the
   survey of math functions behind the table on the GPU page (results in `bench/gpu-math/`),
   and `pixi run python gpu/chains_check.py --float64` compares the many-chain sampler with
   CPU NUTS on the five benchmark models. `pixi run python gpu/l4_run.py` runs the tests and
   every GPU measurement behind the docs (about 5 to 7 hours on an L4) and writes the records to
   `bench/gcp/gpu-l4/issue56/` and `bench/gpu-roundtrip/`; then run `pixi run docs-assets`.
   Logs from the L4 runs are in `bench/gcp/gpu-l4/`.

## Adding an op

1. **Find it.** Run `missing_ops` on the graph that fails (see the
   [troubleshooting guide](https://github.com/ian-flores/pytensor-mojo/blob/main/docs/guide/troubleshooting.md)), or `pixi run census-phase4`.
2. **Scalar op.** Add an entry to `_sop_table` in `pytensor_mojo/ndcodegen.py`, mapping the
   PyTensor scalar op class to a Mojo expression template over `SIMD[DType.float64, w]`. Prefer
   libm through `external_call` where it is correctly rounded. Otherwise implement it in the
   generated header with a documented algorithm.
3. **Tensor op.** Add a branch to `Codegen.node`, add the class to `_TENSOR_OK` (used by
   `missing_ops`), and add a note in `TENSOR_NOTES` in `docs/gen/build_assets.py`.
4. **Tests:**
   - a unit test against the C backend through the `MOJO_ND` mode;
   - for special functions, an accuracy row in `bench/phase4_accuracy.py` with a justified
     limit in `tests/test_special.py`, plus a gradient test;
   - a model-level test against PyMC at rtol 1e-10.
5. **Docs.** Run `pixi run docs-assets` and update `CHANGELOG.md`.

## Pull requests

- **Scope.** Keep each PR to one feature.
- **Description.** Include the test output and, for performance changes, the benchmark table.
