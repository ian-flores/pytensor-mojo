# MovieLens convergence with longer chains and blocked updates

This follow-up uses the same pinned notebook through the model definition,
including the notebook's RNG seed of 827 for the split. All runs use the
same 90,000 observed ratings, 10,000 held-out ratings and ten latent factors.
The sampler seed only controls the chains. See the [per-run results](pmf_study_linux_x86_64.json). The checks concern each held-out
rating's conditional mean before clipping or observation noise.

## Results

For this model use `--sampler blocked --rho -0.8 --sweeps 16` with the
default 2,000 retained draws and 500 warmup sweeps. Seeds 100 and 101 both
cleared the per-rating screens of R-hat below 1.01 and bulk ESS at least 400.
The largest difference between chain means for any rating fell from
0.636 stars for 2,000-draw NUTS to 0.082 and 0.069 stars. Both blocked runs
had per-chain test RMSE between 0.9274 and 0.9278. The gain is in agreement
between chains. The models have the same priors and likelihood.

At seed 100, ordinary blocked Gibbs still left 1,518 ratings above the
R-hat threshold. An exploratory 500-draw pilot informed the choice of
negative correlation. Holding the number of sweeps at 2,000, overrelaxation
reduced the count to 53. The final configuration uses more post-warmup
updates to obtain 2,000 retained draws. This is a convergence diagnostic
on one data split. It does not establish a general sampler ranking or
guarantee convergence. The historical notebook remains separate.

For the two detailed runs at seed 100, each column below counts quantities
with R-hat at least 1.01. Both use 2,000 retained draws per chain.

| Quantity | Count | NUTS | Overrelaxed, 16 sweeps |
|---|---:|---:|---:|
| Raw factor coordinates | 26,250 | 25,874 | 0 |
| Jointly aligned factor coordinates | 26,250 | 2,778 | 0 |
| User and movie row lengths | 2,625 | 58 | 0 |
| Held-out conditional means | 10,000 | 855 | 0 |

The worst R-hat among the aligned coordinates fell from 1.134 to 1.003.
The row-length and held-out checks are invariant under any shared rotation.
The first 500 retained NUTS draws reproduced the original prediction
summaries from [the earlier run](pmf_mixing_linux_x86_64.json) exactly.
There were no divergences or maximum-depth hits in the longer NUTS run.

## Conditional geometry

The blocked sampler exploits the conditional distribution of each row.
Given all movie factors, the user rows are independent. For one user, let
`Z` contain the factors of the movies that user rated and `y` the corresponding
ratings. The precision is `P = alpha_u I + alpha ZᵀZ` and the mean solves
`P m = alpha Zᵀy`. A sweep updates all users, then all movies with the new
user factors and the movie prior precision. A row with no observations
uses its prior. No missing ratings enter the likelihood.

With `P = L Lᵀ` the update is
`x' = m + rho (x - m) + sqrt(1 - rho²) L⁻ᵀ z` for independent standard
normal noise `z`. It preserves the Gaussian conditional because the old
state and noise contribute covariance fractions `rho²` and `1 - rho²`.
Ordinary Gibbs uses `rho = 0`. Negative correlation tends to move past the
conditional mean, helping the chain explore directions where user and
movie factors move together. The Mojo kernel uses triangular solves.

Each blocked chain starts independently from the priors. At each save the
live user and movie factors receive the same random orthogonal transformation.
This samples equivalent orientations under the isotropic priors. It can
improve raw-coordinate diagnostics on its own. It cannot change any rating
prediction or row length. Those invariant quantities are the main checks.

Each run first checks the PyMC log density and gradient at 20 points.
Before blocked sampling, a separate check uses PyMC gradients at 20 sets
of opposing factors per side. It checks that the conditional mean has zero
gradient and that the squared length of each noise vector matches the
quadratic form of its mapped displacement. The tolerances are 1e-10
absolute and relative, respectively.

## Reproduction

Run each command in a fresh isolated gallery process after `gallery-fetch`
and `build-sampler`. Four chains, 500 warmup steps and 2,000 saved draws
per chain are the study defaults. For blocked sampling the warmup count
is discarded sweeps. The 16-sweep configuration performs 32,000 further
sweeps per chain and saves every sixteenth state to bound memory. The
factor arrays alone take about 1.6 GiB. Only aggregate statistics are
written to disk by the study command.

```bash
OUT=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
pixi run --locked -e gallery python bench/gallery/pmf_study.py \
  --sampler nuts --all-factors --out "$OUT/pmf-long.json"
pixi run --locked -e gallery python bench/gallery/pmf_study.py \
  --sampler blocked --rho 0 --sweeps 1 --out "$OUT/pmf-gibbs.json"
pixi run --locked -e gallery python bench/gallery/pmf_study.py \
  --sampler blocked --rho -0.8 --sweeps 1 --out "$OUT/pmf-relaxed.json"
pixi run --locked -e gallery python bench/gallery/pmf_study.py \
  --sampler blocked --rho -0.8 --sweeps 16 --all-factors --out "$OUT/pmf-blocked.json"
pixi run --locked -e gallery python bench/gallery/pmf_study.py \
  --sampler blocked --rho -0.8 --sweeps 16 --seed 101 --out "$OUT/pmf-repeat.json"
```
