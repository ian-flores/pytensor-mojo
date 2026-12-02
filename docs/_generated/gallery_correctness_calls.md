| notebook | call | verdict | reasons | R-hat | min ESS bulk | div. (ours / PyMC) | max mean z | max sd z |
|---|---:|---|---|---:|---:|---|---:|---:|
| CFA_SEM | 0 | pass (nutpie) | - | 1.011 | 471 | 0 / - | - | - |
| Diagnosing_biased_Inference_with_Divergences | 0 | unconverged | every baseline has R-hat >= 1.05 (min 1.186); ours 1.189 | 1.189 | 17 | 2 / 41 | 1.4 | 1.7 |
| Diagnosing_biased_Inference_with_Divergences | 1 | unconverged | every baseline has R-hat >= 1.05 (min 1.060); ours 1.017 | 1.017 | 149 | 8 / 84 | 1.0 | 1.8 |
| GLM-discrete-choice_models | 0 | known-bug | known backend bug: NaN softmax gradient at extreme points (an ndcodegen fix is in progress) | - | - | - / - | - | - |
| GLM-discrete-choice_models | 1 | known-bug | known backend bug: NaN softmax gradient at extreme points (an ndcodegen fix is in progress) | - | - | - / - | - | - |
| GLM-discrete-choice_models | 2 | known-bug | known backend bug: NaN softmax gradient at extreme points (an ndcodegen fix is in progress) | - | - | - / - | - | - |
| LKJ | 0 | pass (nutpie) | - | 1.002 | 4277 | 0 / - | - | - |
| conditional_autoregressive_priors | 2 | fail | R-hat 1.053 (PyMC 1.027, nutpie 1.016) | 1.053 | 144 | 0 / 0 | 3.1 | 3.1 |
| dp_mix | 0 | unconverged | every baseline has R-hat >= 1.05 (min 1.348); ours 1.740 | 1.740 | 6 | 126 / 178 | 3.3 | 2.9 |
| dp_mix | 1 | unconverged | every baseline has R-hat >= 1.05 (min 2.235); ours 2.845 | 2.845 | 5 | 108 / 82 | 3.7 | 36.5 |
| empirical-approx-overview | 0 | fail | R-hat 1.051 (PyMC 1.006, nutpie 1.023) | 1.051 | 67 | 0 / - | 2.4 | 3.0 |
| factor_analysis | 0 | unconverged | every baseline has R-hat >= 1.05 (min 2.749); ours 3.231 | 3.231 | 4 | 0 / 0 | 2.3 | 3.9 |
| fast_sampling_with_jax_and_numba | 0 | unconverged | every baseline has R-hat >= 1.05 (min 1.535); ours 1.736 | 1.736 | 6 | 0 / 0 | 2.4 | 3.9 |
| fast_sampling_with_jax_and_numba | 1 | unconverged | every baseline has R-hat >= 1.05 (min 1.535); ours 1.736 | 1.736 | 6 | 0 / 0 | 2.6 | 3.9 |
| fast_sampling_with_jax_and_numba | 2 | unconverged | every baseline has R-hat >= 1.05 (min 1.535); ours 1.736 | 1.736 | 6 | 0 / 0 | 4.4 | 4.0 |
| fast_sampling_with_jax_and_numba | 3 | unconverged | every baseline has R-hat >= 1.05 (min 1.535); ours 1.736 | 1.736 | 6 | 0 / 0 | 3.7 | 3.5 |
| probabilistic_matrix_factorization | 0 | not-reached | notebook timeout before our backend ran | - | - | - / - | - | - |
| putting_workflow | 2 | fail | R-hat 1.744 (PyMC 1.541, nutpie 1.019) | 1.744 | 6 | 1017 / 1514 | 1.1 | 0.9 |
| putting_workflow | 3 | unconverged | every baseline has R-hat >= 1.05 (min 1.538); ours 1.006 | 1.006 | 991 | 0 / 0 | 1.2 | 3.4 |
| survival_analysis | 0 | fail (nutpie too) | mean z 7.6 (lambda0[36]); sd z 25.1 (lambda0[49]) | 5.545 | 4 | 0 / 0 | 7.6 | 25.1 |
| variational_api_quickstart | 2 | unconverged | every baseline has R-hat >= 1.05 (min 1.066); ours 1.261 | 1.261 | 12 | 0 / 0 | 0.4 | 0.4 |
