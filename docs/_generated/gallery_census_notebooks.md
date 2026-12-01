| section | notebook | tier | failure | calls A/B/C (tier reached) | missing ops | logp match | plain s | PyMC / nutpie / NumPyro s | Phase 3 h | error |
|---|---|---|---|---|---|---|---:|---|---:|---|
| bart | bart_categorical_hawks | C | - | 0/0/2 | - | 0/0 | 248 | 206 / - / - | 0.3 | - |
| bart | bart_heteroscedasticity | C | - | 0/0/1 | - | 0/0 | 65.0 | 86.2 / - / - | 0.1 | - |
| bart | bart_introduction | C | - | 0/0/3 | - | 0/0 | 92.4 | 64.2 / - / - | 0.1 | - |
| bart | bart_quantile_regression | C | - | 0/0/3 | - | 0/0 | 663 (est.) | 512 / - / - | 0.8 | - |
| case_studies | BEST | A | - | 1/0/0 | - | 1/1 | 10.9 (est.) | 1.16 / 2.08 / 2.62 | 0.0 | - |
| case_studies | CFA_SEM | X | X-upstream | 1/0/0 (A) | - | 1/1 | 27.8 (error) | - / 5.79 / 9.95 | 0.1 | cell 12: AttributeError: 'DataTree' object has no attribute 'extend' |
| case_studies | GEV | A | - | 1/0/0 | - | 1/1 | 13.0 (est.) | 3.12 / 2.47 / 3.15 | 0.0 | - |
| case_studies | bayesian_sem_workflow | X | X-upstream | 0/0/0 | - | 0/0 | 5.94 (error) | - / - / - | 0.0 | cell 14: AttributeError: 'DataTree' object has no attribute 'extend' |
| case_studies | bayesian_workflow | X | X-upstream | 0/0/0 | - | 0/0 | 4.12 (error) | - / - / - | 0.0 | cell 1: KeyError: 'arviz-variat' |
| case_studies | binning | A | - | 6/0/0 | - | 6/6 | 64.5 (est.) | 21.7 / 9.66 / 16.2 | 0.2 | - |
| case_studies | factor_analysis | B | - | 1/2/1 | `OpFromGraph` | 1/1 | 42.0 (est.) | 15.1 / 6.40 / 19.5 | 0.4 | - |
| case_studies | hierarchical_partial_pooling | A | - | 1/0/0 | - | 1/1 | 11.1 (est.) | 2.22 / 1.79 / 3.97 | 0.0 | - |
| case_studies | item_response_nba | A | - | 1/0/0 | - | 1/1 | 117 (est.) | 84.9 / 64.4 / 97.2 | 1.0 | - |
| case_studies | occupancy | B | - | 0/1/0 | `codegen-error: mojo build: cannot implicitly convert '*' value to '*'` | 0/0 | 26.8 (est.) | 3.14 / 2.98 / 3.82 | 0.1 | - |
| case_studies | probabilistic_matrix_factorization | A | timeout | 1/0/0 | - | 1/1 | 464 (error) | 282 / 423 / - | 8.6+ | A cell timed out while it was being executed, after 1200 seconds. The message was: Cell ex |
| case_studies | putting_workflow | A | - | 5/0/0 | - | 5/5 | 83.7 (est.) | 52.3 / 14.6 / 9.77 | 0.3 | - |
| case_studies | reinforcement_learning | B | - | 0/2/0 | `IncSubtensor` | 0/0 | 25.0 (est.) | 2.54 / 3.24 / 5.04 | 0.1 | - |
| case_studies | reliability_and_calibrated_prediction | A | - | 2/0/0 | - | 2/2 | 321 (est.) | 6.22 / 5.91 / 7.39 | 0.2 | - |
| case_studies | rugby_analytics | A | - | 1/0/0 | - | 1/1 | 24.8 (est.) | 3.27 / 2.51 / 3.56 | 0.0 | - |
| case_studies | ssm_hurricane_tracking | X | X-upstream | 0/0/0 | - | 0/0 | 3.50 (error) | - / - / - | 0.0 | cell 3: ModuleNotFoundError: No module named 'arviz.preview' |
| case_studies | topological_posterior_predictive_checks | X | X-upstream | 1/0/0 (A) | - | 1/1 | 13.3 (error) | 2.76 / 4.61 / 2.85 | 0.2 | cell 14: AttributeError: 'DataTree' object has no attribute 'to_array' |
| causal_inference | GLM-simpsons-paradox | X | X-upstream | 1/0/0 (A) | - | 1/1 | 9.49 (error) | 0.88 / 1.95 / 3.66 | 0.0 | cell 26: AttributeError: 'DataTree' object has no attribute 'extend' |
| causal_inference | assurance_planning_simulation | A | - | 2/0/0 | - | 2/2 | 60.5 (est.) | 1.92 / 2.46 / 4.83 | 0.1 | - |
| causal_inference | bayesian_ab_testing_introduction | X | X-upstream | 0/0/0 | - | 0/0 | 3.99 (error) | - / - / - | 0.0 | cell 14: TypeError: sample_prior_predictive() got an unexpected keyword argument 'samples' |
| causal_inference | bayesian_nonparametric_causal | X | X-upstream | 0/0/0 | - | 0/0 | 6.86 (error) | - / - / - | 0.0 | cell 25: AttributeError: module 'pymc' has no attribute 'MutableData' |
| causal_inference | difference_in_differences | X | X-upstream | 0/0/0 | - | 0/0 | 4.31 (error) | - / - / - | 0.0 | cell 23: AttributeError: module 'pymc' has no attribute 'MutableData' |
| causal_inference | excess_deaths | X | X-upstream | 0/0/0 | - | 0/0 | 4.51 (error) | - / - / - | 0.0 | cell 23: AttributeError: module 'pymc' has no attribute 'MutableData' |
| causal_inference | interrupted_time_series | X | X-upstream | 0/0/0 | - | 0/0 | 4.87 (error) | - / - / - | 0.0 | cell 16: AttributeError: module 'arviz' has no attribute 'plot_hdi' |
| causal_inference | interventional_distribution | X | X-upstream | 0/0/0 | - | 0/0 | 5.33 (error) | - / - / - | 0.0 | cell 21: TypeError: sample_prior_predictive() got an unexpected keyword argument 'samples' |
| causal_inference | interventional_what_if_do_operator | A | - | 1/0/0 | - | 1/1 | 11.6 (est.) | 1.48 / 1.99 / 3.90 | 0.0 | - |
| causal_inference | mediation_analysis | A | - | 2/0/0 | - | 2/2 | 17.9 (est.) | 2.88 / 3.35 / 4.41 | 0.1 | - |
| causal_inference | moderation_analysis | X | X-upstream | 0/0/0 | - | 0/0 | 4.19 (error) | - / - / - | 0.0 | cell 11: AttributeError: module 'pymc' has no attribute 'ConstantData' |
| causal_inference | multiple_experiments_meta_analysis | A | - | 4/0/0 | - | 4/4 | 26.0 (est.) | 8.10 / 5.19 / 9.38 | 0.1 | - |
| causal_inference | regression_discontinuity | X | X-upstream | 0/0/0 | - | 0/0 | 4.27 (error) | - / - / - | 0.0 | cell 7: AttributeError: module 'pymc' has no attribute 'MutableData' |
| causal_inference | sensitivity_unmeasured_confounding | A | - | 7/0/0 | - | 7/7 | 39.6 (est.) | 12.0 / 6.90 / 12.0 | 0.2 | - |
| core_notebooks | GLM_linear | X | X-upstream | 2/0/0 (A) | - | 2/2 | 9.34 (error) | 2.23 / 2.81 / 4.75 | 0.0 | cell 17: ValueError: Keyword arguments ['figsize'] have been passed as **kwargs but have no active  |
| core_notebooks | dimensionality | C | - | 0/0/0 | - | 0/0 | 12.1 (est.) | - / - / - | 0.0 | - |
| core_notebooks | dims_module | X | X-upstream | 0/0/0 | - | 0/0 | 5.93 (error) | - / - / - | 0.0 | cell 55: ValueError: Variable name 'knots' conflicts with an existing dimension name. |
| core_notebooks | model_comparison | A | - | 2/0/0 | - | 2/2 | 13.1 (est.) | 2.27 / 2.14 / 5.01 | 0.0 | - |
| core_notebooks | posterior_predictive | A | - | 2/0/0 | - | 2/2 | 18.5 (est.) | 2.82 / 3.03 / 4.11 | 0.0 | - |
| core_notebooks | pymc_overview | A | - | 3/0/2 | - | 3/3 | 29.7 (est.) | 9.90 / 4.71 / 8.19 | 0.1 | - |
| core_notebooks | pymc_pytensor | X | X-upstream | 0/0/0 | - | 0/0 | 3.60 (error) | - / - / - | 0.0 | cell 41: AttributeError: module 'pytensor' has no attribute 'clone_replace' |
| diagnostics_and_criticism | Bayes_factor | A | - | 2/0/2 | - | 2/2 | 17.3 (est.) | 4.10 / 2.26 / 3.28 | 0.0 | - |
| diagnostics_and_criticism | Diagnosing_biased_Inference_with_Divergences | X | X-upstream | 2/0/0 (A) | - | 2/2 | 8.40 (error) | 2.28 / 2.11 / 4.76 | 0.1 | cell 30: ValueError: ref_dim length (2) does not match reference values length (1) for data variabl |
| diagnostics_and_criticism | model_averaging | A | - | 2/0/0 | - | 2/2 | 18.5 (est.) | 5.28 / 2.77 / 4.83 | 0.1 | - |
| diagnostics_and_criticism | sampler-stats | A | - | 1/0/1 | - | 1/1 | 11.9 (est.) | 3.50 / 1.50 / 2.55 | 0.0 | - |
| fundamentals | data_container | A | - | 15/0/0 | - | 15/15 | 73.7 (est.) | 13.7 / 11.8 / 24.4 | 0.3 | - |
| gaussian_processes | GP-Births | X | X-upstream | 0/0/0 | - | 0/0 | 5.66 (error) | - / - / - | 0.0 | cell 38: TypeError: tensor_constructor() got an unexpected keyword argument 'mutable' |
| gaussian_processes | GP-Circular | X | X-upstream | 0/0/0 | - | 0/0 | 3.80 (error) | - / - / - | 0.0 | cell 1: ModuleNotFoundError: No module named 'pymc3' |
| gaussian_processes | GP-Heteroskedastic | X | X-upstream | 1/0/0 (A) | - | 1/1 | 18.2 (error) | 12.4 / 10.5 / 26.9 | 0.2 | cell 12: AttributeError: 'DataTree' object has no attribute 'stack' |
| gaussian_processes | GP-Kron | X | X-upstream | 0/0/0 | - | 0/0 | 4.26 (error) | - / - / - | 0.0 | cell 5: ValueError: Style arviz-whitegrid not found. |
| gaussian_processes | GP-Latent | X | X-upstream | 0/1/0 (B) | `codegen-error: KeyError MatrixTranspose.0` | 0/0 | 10.3 (error) | 7.39 / 5.75 / 11.2 | 0.1 | cell 10: NotImplementedError: Selecting via tags is deprecated, and selecting multiple items should |
| gaussian_processes | GP-Marginal | X | X-upstream | 1/0/0 (A) | - | 1/1 | 18.3 (error) | 3.54 / 3.97 / 8.27 | 0.2 | cell 15: KeyError: 1 |
| gaussian_processes | GP-MaunaLoa | X | X-upstream | 0/0/0 | - | 0/0 | 3.36 (error) | - / - / - | 0.0 | cell 21: TypeError: Marginal.marginal_likelihood() missing 1 required positional argument: 'sigma' |
| gaussian_processes | GP-MaunaLoa2 | X | X-upstream | 0/0/0 | - | 0/0 | 3.84 (error) | - / - / - | 0.0 | cell 3: ModuleNotFoundError: No module named 'pymc3' |
| gaussian_processes | GP-MeansAndCovs | C | - | 0/0/0 | - | 0/0 | 21.5 (est.) | - / - / - | 0.0 | - |
| gaussian_processes | GP-SparseApprox | X | X-upstream | 0/0/0 | - | 0/0 | 2.28 (error) | - / - / - | 0.0 | cell 2: ModuleNotFoundError: No module named 'pymc3' |
| gaussian_processes | GP-TProcess | X | X-upstream | 0/0/0 | - | 0/0 | 4.64 (error) | - / - / - | 0.0 | cell 5: ValueError: lam value too large |
| gaussian_processes | GP-smoothing | C | - | 0/0/0 | - | 0/0 | 6.93 (est.) | - / - / - | 0.0 | - |
| gaussian_processes | HSGP-Advanced | X | X-upstream | 0/0/0 | - | 0/0 | 4.29 (error) | - / - / - | 0.0 | cell 3: ValueError: Style arviz-whitegrid not found. |
| gaussian_processes | HSGP-Basic | X | X-upstream | 0/0/0 | - | 0/0 | 4.80 (error) | - / - / - | 0.0 | cell 5: ValueError: Style arviz-whitegrid not found. |
| gaussian_processes | HSGP-Boundary-Conditions | B | - | 8/4/0 | `codegen-error: mojo build: invalid call to '*': value passed to '*' cannot be converted from '*' to '*'` | 8/8 | 159 (est.) | 71.4 / 19.9 / 36.1 | 0.5 | - |
| gaussian_processes | MOGP-Coregion-Hadamard | X | X-upstream | 1/0/0 (A) | - | 1/1 | 108 (error) | 177 / 88.1 / 293 | 4.8 | cell 30: ValueError: Requested 43 subplots, which exceeds rcParams['plot.max_subplots']=40. Reduce  |
| gaussian_processes | gaussian_process | C | - | 0/0/1 | - | 0/0 | 36.2 (est.) | 24.2 / - / - | 0.0 | - |
| gaussian_processes | log-gaussian-cox-process | X | X-upstream | 1/0/0 (A) | - | 1/1 | 31.1 (error) | 60.8 / 26.8 / 74.3 | 0.7 | cell 30: AttributeError: 'DataTree' object has no attribute 'extend' |
| generalized_linear_models | GLM-binomial-regression | A | - | 1/0/0 | - | 1/1 | 11.3 (est.) | 1.11 / 2.11 / 2.77 | 0.0 | - |
| generalized_linear_models | GLM-discrete-choice_models | A | - | 4/0/0 | - | 1/4 | 139 (est.) | 41.3 / 34.0 / 43.1 | 0.6 | - |
| generalized_linear_models | GLM-hierarchical-binomial-model | A | - | 1/0/0 | - | 1/1 | 16.5 (est.) | 4.82 / 2.55 / 7.05 | 0.1 | - |
| generalized_linear_models | GLM-missing-values-in-covariates | X | X-upstream | 0/0/0 | - | 0/0 | 5.78 (error) | - / - / - | 0.0 | cell 59: TypeError: sample_prior_predictive() got an unexpected keyword argument 'samples' |
| generalized_linear_models | GLM-model-selection | X | X-upstream | 1/0/0 (A) | - | 1/1 | 6.38 (error) | 1.07 / 1.76 / 1.97 | 0.0 | cell 23: TypeError: summary() got an unexpected keyword argument 'stat_funcs' |
| generalized_linear_models | GLM-negative-binomial-regression | A | - | 1/0/0 | - | 1/1 | 29.5 (est.) | 19.4 / 12.0 / 17.0 | 0.2 | - |
| generalized_linear_models | GLM-ordinal-features | ? | data-unavailable | 0/0/0 | - | 0/0 | 4.73 (error) | - / - / - | 0.0 | cell 15: HTTPError: HTTP Error 404: Not Found |
| generalized_linear_models | GLM-ordinal-regression | X | X-upstream | 0/0/0 | - | 0/0 | 4.77 (error) | - / - / - | 0.0 | cell 15: AttributeError: module 'pymc.distributions.transforms' has no attribute 'univariate_ordere |
| generalized_linear_models | GLM-out-of-sample-predictions | A | - | 1/0/0 | - | 1/1 | 15.0 (est.) | 1.93 / 2.19 / 2.97 | 0.0 | - |
| generalized_linear_models | GLM-poisson-regression | X | X-upstream | 1/0/0 (A) | - | 1/1 | 7.73 (error) | 2.16 / 2.29 / 3.94 | 0.0 | cell 34: TypeError: cannot directly convert a DataTree into a numpy array. Instead, create an xarra |
| generalized_linear_models | GLM-robust | A | - | 2/0/0 | - | 2/2 | 16.9 (est.) | 2.54 / 2.44 / 4.90 | 0.0 | - |
| generalized_linear_models | GLM-robust-heteroscedastic | A | - | 13/0/0 | - | 13/13 | 125 (est.) | 79.4 / 12.0 / 24.5 | 0.3 | - |
| generalized_linear_models | GLM-robust-with-outlier-detection | X | X-upstream | 1/0/0 (A) | - | 1/1 | 10.3 (error) | 4.56 / 1.89 / 2.43 | 0.0 | cell 35: ValueError: Keyword arguments ['compact'] have been passed as **kwargs but have no active  |
| generalized_linear_models | GLM-rolling-regression | X | X-upstream | 1/0/0 (A) | - | 1/1 | 6.45 (error) | 1.10 / 1.93 / 2.17 | 0.0 | cell 11: AttributeError: module 'arviz' has no attribute 'plot_hdi' |
| generalized_linear_models | GLM-truncated-censored-regression | A | - | 4/0/0 | - | 4/4 | 26.3 (est.) | 3.68 / 4.05 / 9.88 | 0.1 | - |
| generalized_linear_models | multilevel_modeling | X | X-upstream | 0/0/0 | - | 0/0 | 4.72 (error) | - / - / - | 0.0 | cell 25: AttributeError: 'DataTree' object has no attribute 'squeeze' |
| howto | LKJ | X | X-upstream | 1/0/0 (A) | - | 1/1 | 13.3 (error) | - / 5.29 / 4.58 | 0.1 | cell 19: KeyError: "'axis' is not a valid dimension or coordinate for Dataset with dimensions Froze |
| howto | Missing_Data_Imputation | X | X-upstream | 0/1/0 (B) | `AdvancedIncSubtensor[bool mask]`, `AdvancedSubtensor[bool mask]` | 0/0 | 92.2 (error) | - / 3.98 / 6.36 | 0.1 | cell 25: AttributeError: 'DataTree' object has no attribute 'extend' |
| howto | blackbox_external_likelihood_numpy | X | X-upstream | 0/0/1 (C) | - | 0/0 | 6.73 (error) | 1.83 / - / - | 0.0 | cell 28: ValueError: Keyword arguments ['lines'] have been passed as **kwargs but have no active ae |
| howto | copula-estimation | X | X-upstream | 1/0/0 (A) | - | 1/1 | 8.03 (error) | 0.98 / 1.90 / 1.73 | 0.0 | cell 18: AttributeError: module 'arviz' has no attribute 'plot_posterior' |
| howto | howto_debugging | X | X-upstream | 0/0/0 | - | 0/0 | 4.89 (error) | - / - / - | 0.0 | cell 14: ValueError: scale < 0 |
| howto | hypothesis_testing | A | - | 1/0/0 | - | 1/1 | 11.8 (est.) | 2.15 / 1.79 / 2.08 | 0.0 | - |
| howto | marginalizing-models | X | X-upstream | 2/0/1 (A) | - | 2/2 | 8.66 (error) | 2.59 / 2.18 / 3.08 | 0.0 | cell 18: TypeError: recover() takes 1 positional argument but 2 positional arguments (and 1 keyword |
| howto | model_builder | X | X-upstream | 1/0/0 (A) | - | 1/1 | 7.00 (error) | 0.75 / 1.74 / 3.00 | 0.0 | cell 7: AttributeError: 'DataTree' object has no attribute 'extend' |
| howto | spline | X | X-upstream | 0/0/0 | - | 0/0 | 5.33 (error) | - / - / - | 0.0 | cell 22: AttributeError: 'DataTree' object has no attribute 'extend' |
| howto | updating_priors | X | X-upstream | 0/0/0 | - | 0/0 | 3.97 (error) | - / - / - | 0.0 | cell 2: ValueError: Style arviz-white not found. |
| howto | wrapping_jax_function | X | X-upstream | 0/0/0 | - | 0/0 | 3.93 (error) | - / - / - | 0.0 | cell 4: ModuleNotFoundError: No module named 'pymc.sampling_jax' |
| introductory | api_quickstart | A | - | 6/0/3 | - | 6/6 | 75.4 (est.) | 44.0 / 4.65 / 10.8 | 0.2 | - |
| mixture_models | dependent_density_regression | X | X-upstream | 0/0/1 (C) | - | 0/0 | 190 (error) | 241 / - / - | 0.3 | cell 27: ValueError: Can not extract posterior from <xarray.DataTree 'predictions'> Group: /predict |
| mixture_models | dirichlet_mixture_of_multinomials | X | X-upstream | 1/0/0 (A) | - | 1/1 | 7.79 (error) | 0.96 / 1.79 / 3.95 | 0.0 | cell 11: TypeError: plot_trace() missing 1 required positional argument: 'dt' |
| mixture_models | discrete_markov_chain_marginalization | A | - | 2/0/0 | - | 2/2 | 22.2 (est.) | 2.06 / 3.62 / 4.65 | 0.1 | - |
| mixture_models | dp_mix | A | - | 2/0/0 | - | 2/2 | 370 (est.) | 343 / 38.2 / 174 | 1.5 | - |
| mixture_models | gaussian_mixture_model | A | - | 1/0/0 | - | 1/1 | 16.3 (est.) | 2.17 / 2.73 / 4.59 | 0.1 | - |
| mixture_models | marginalized_gaussian_mixture_model | X | X-upstream | 0/0/0 | - | 0/0 | 4.50 (error) | - / - / - | 0.0 | cell 1: ModuleNotFoundError: No module named 'pymc3' |
| ode_models | ODE_API_introduction | X | X-upstream | 0/0/0 | - | 0/0 | 4.34 (error) | - / - / - | 0.0 | cell 0: ModuleNotFoundError: No module named 'pymc3' |
| ode_models | ODE_API_shapes_and_benchmarking | X | X-upstream | 0/0/0 | - | 0/0 | 4.01 (error) | - / - / - | 0.0 | cell 2: ModuleNotFoundError: No module named 'pymc3' |
| ode_models | ODE_Lotka_Volterra_multiple_ways | X | X-upstream | 0/0/1 (C) | - | 0/0 | 84.7 (error) | 76.4 / - / - | 0.1 | cell 42: ValueError: Keyword arguments ['kind'] have been passed as **kwargs but have no active aes |
| ode_models | ODE_with_manual_gradients | X | X-upstream | 0/0/0 | - | 0/0 | 3.95 (error) | - / - / - | 0.0 | cell 0: ModuleNotFoundError: No module named 'pymc3' |
| samplers | DEMetropolisZ_EfficiencyComparison | X | X-upstream | 1/0/4 (A) | - | 1/1 | 63.2 (error) | 53.3 / 1.96 / 2.79 | 0.1 | cell 35: TypeError: list indices must be integers or slices, not str |
| samplers | DEMetropolisZ_tune_drop_fraction | X | X-upstream | 0/0/0 | - | 0/0 | 4.97 (error) | - / - / - | 0.0 | cell 13: AttributeError: module 'arviz' has no attribute 'data' |
| samplers | SMC-ABC_Lotka-Volterra_example | X | X-upstream | 0/0/1 (C) | - | 0/0 | 15.3 (error) | 13.4 / - / - | 0.0 | cell 11: AttributeError: 'DataTree' object has no attribute 'extend' |
| samplers | SMC2_gaussians | X | X-upstream | 0/0/1 (C) | - | 0/0 | 7.25 (error) | 2.72 / - / - | 0.0 | cell 8: ValueError: Keyword arguments ['compact', 'kind'] have been passed as **kwargs but have no |
| samplers | fast_sampling_with_jax_and_numba | A | - | 4/0/0 | - | 4/4 | 449 (est.) | 65.8 / 14.9 / 113 | 1.0 | - |
| samplers | sampling_compound_step | C | - | 0/0/4 | - | 0/0 | 9.33 (est.) | 2.86 / - / - | 0.0 | - |
| samplers | sampling_conjugate_step | X | X-upstream | 0/0/1 (C) | - | 0/0 | 5.98 (error) | - / - / - | 0.0 | cell 19: KeyError: 'diverging' |
| spatial | conditional_autoregressive_priors | X | X-upstream | 3/0/0 (A) | - | 3/3 | 16.7 (error) | 14.7 / 6.96 / 11.7 | 0.1 | cell 32: AttributeError: module 'arviz' has no attribute 'plot_density' |
| spatial | malaria_prevalence | X | X-upstream | 0/1/0 (B) | `codegen-error: mojo build: invalid call to '*': value passed to '*' cannot be converted from '*' to '*'` | 0/0 | 36.7 (error) | 195 / 10.0 / 28.5 | 0.6 | cell 39: AttributeError: module 'arviz' has no attribute 'plot_ppc' |
| spatial | nyc_bym | A | - | 1/0/0 | - | 1/1 | 103 (est.) | 23.6 / 11.5 / 32.3 | 0.3 | - |
| statistical_rethinking_lectures | 02-The_Garden_of_Forking_Data | C | - | 0/0/0 | - | 0/0 | 6.00 (est.) | - / - / - | 0.0 | - |
| statistical_rethinking_lectures | 03-Geocentric_Models | X | X-upstream | 6/0/0 (A) | - | 6/6 | 32.7 (error) | 18.1 / 6.98 / 11.1 | 0.2 | cell 25: AttributeError: module 'arviz' has no attribute 'plot_hdi' |
| statistical_rethinking_lectures | 04-Categories_&_Curves | X | X-upstream | 0/0/0 | - | 0/0 | 4.50 (error) | - / - / - | 0.0 | cell 7: IndexError: only integers, slices (`:`), ellipsis (`...`), numpy.newaxis (`None`) and inte |
| statistical_rethinking_lectures | 05-Elemental_Confounds | X | X-upstream | 1/0/0 (A) | - | 1/1 | 9.29 (error) | 2.98 / 2.00 / 2.68 | 0.0 | cell 48: ValueError: Keyword arguments ['ax'] have been passed as **kwargs but have no active aesth |
| statistical_rethinking_lectures | 06-Good_&_Bad_Controls | X | X-upstream | 2/0/0 (A) | - | 2/2 | 9.31 (error) | 2.20 / 2.55 / 4.48 | 0.0 | cell 29: KeyError: 'posterior' |
| statistical_rethinking_lectures | 07-Fitting_Over_&_Under | X | X-upstream | 2/0/0 (A) | - | 2/2 | 10.5 (error) | 3.07 / 2.97 / 4.35 | 0.1 | cell 28: TypeError: compare() got an unexpected keyword argument 'scale' |
| statistical_rethinking_lectures | 08-Markov_Chain_Monte_Carlo | X | X-upstream | 1/0/0 (A) | - | 1/1 | 11.9 (error) | 2.14 / 1.71 / 2.71 | 0.0 | cell 54: ValueError: Keyword arguments ['compact', 'legend'] have been passed as **kwargs but have  |
| statistical_rethinking_lectures | 09-Modeling_Events | X | X-upstream | 0/0/0 | - | 0/0 | 24.2 (error) | - / - / - | 0.0 | cell 31: IndexError: only integers, slices (`:`), ellipsis (`...`), numpy.newaxis (`None`) and inte |
| statistical_rethinking_lectures | 10-Counts_&_Hidden_Confounds | X | X-upstream | 1/0/0 (A) | - | 1/1 | 8.30 (error) | 1.98 / 2.24 / 3.70 | 0.0 | cell 17: ValueError: Keyword arguments ['ax'] have been passed as **kwargs but have no active aesth |
| statistical_rethinking_lectures | 11-Ordered_Categories | X | X-upstream | 0/0/0 | - | 0/0 | 4.79 (error) | - / - / - | 0.0 | cell 20: AttributeError: module 'pymc.distributions.transforms' has no attribute 'univariate_ordere |
| statistical_rethinking_lectures | 12-Multilevel_Models | X | X-upstream | 20/0/0 (A) | - | 20/20 | 20.3 (error) | 19.5 / 14.5 / 51.8 | 0.4 | cell 23: TypeError: hdi got an unexpected keyword argument: 'hdi_prob'. The 'hdi_prob' argument was |
| statistical_rethinking_lectures | 13-Multilevel_Adventures | X | X-upstream | 1/0/0 (A) | - | 1/1 | 8.46 (error) | 2.50 / 2.43 / 4.45 | 0.0 | cell 20: TypeError: hdi got an unexpected keyword argument: 'hdi_prob'. The 'hdi_prob' argument was |
| statistical_rethinking_lectures | 14-Correlated_Features | X | X-upstream | 1/0/0 (A) | - | 1/1 | 11.9 (error) | 7.40 / 5.37 / 8.83 | 0.1 | cell 18: TypeError: plot_dist() takes 1 positional argument but 2 were given |
| statistical_rethinking_lectures | 15-Social_Networks | X | X-upstream | 1/0/0 (A) | - | 1/1 | 14.8 (error) | 95.2 / 5.08 / 32.8 | 0.5 | cell 26: KeyError: 'posterior' |
| statistical_rethinking_lectures | 16-Gaussian_Processes | X | X-upstream | 1/0/0 (A) | - | 1/1 | 15.8 (error) | 4.68 / 2.71 / 18.3 | 0.1 | cell 39: ValueError: alpha (1.000405261905686) is outside 0-1 range |
| statistical_rethinking_lectures | 17-Measurement_and_Misclassification | X | X-upstream | 1/0/0 (A) | - | 1/1 | 8.08 (error) | 0.85 / 1.99 / 3.74 | 0.0 | cell 8: KeyError: 'posterior' |
| statistical_rethinking_lectures | 18-Missing_Data | X | X-upstream | 1/1/0 (B) | `codegen-error: NotImplementedError AdvancedSetSubtensor` | 1/1 | 26.8 (error) | 35.7 / 23.5 / 111 | 0.8 | cell 87: KeyError: 'posterior' |
| statistical_rethinking_lectures | 19-Generalized_Linear_Madness | X | X-upstream | 1/0/0 (A) | - | 1/1 | 8.76 (error) | 4.42 / 2.07 / 3.18 | 0.0 | cell 13: AttributeError: module 'arviz' has no attribute 'plot_hdi' |
| statistical_rethinking_lectures | 20-Horoscopes | C | - | 0/0/0 | - | 0/0 | 4.41 (est.) | - / - / - | 0.0 | - |
| survival_analysis | bayes_param_survival | B | - | 0/2/0 | `codegen-error: mojo build: invalid call to '*': value passed to '*' cannot be converted from '*' to '*'` | 0/0 | 10.4 (est.) | 2.21 / 2.41 / 3.75 | 0.0 | - |
| survival_analysis | censored_data | A | - | 4/0/0 | - | 4/4 | 24.3 (est.) | 5.70 / 5.44 / 9.56 | 0.1 | - |
| survival_analysis | frailty_models | X | X-upstream | 0/0/0 | - | 0/0 | 4.33 (error) | - / - / - | 0.0 | cell 18: AttributeError: module 'pymc' has no attribute 'MutableData' |
| survival_analysis | survival_analysis | X | X-upstream | 1/0/0 (A) | - | 1/1 | 44.4 (error) | 62.5 / 40.4 / 3.52 | 0.4 | cell 27: AttributeError: module 'arviz' has no attribute 'plot_posterior' |
| survival_analysis | weibull_aft | A | - | 3/0/0 | - | 3/3 | 25.7 (est.) | 4.16 / 3.63 / 7.61 | 0.1 | - |
| time_series | AR | A | - | 3/0/0 | - | 3/3 | 18.3 (est.) | 2.89 / 3.33 / 4.37 | 0.1 | - |
| time_series | Air_passengers-Prophet_with_Bayesian_workflow | X | X-upstream | 0/0/0 | - | 0/0 | 4.92 (error) | - / - / - | 0.0 | cell 14: AttributeError: module 'arviz' has no attribute 'extract_dataset' |
| time_series | Euler-Maruyama_and_SDEs | X | X-upstream | 1/0/0 (A) | - | 1/1 | 9.12 (error) | 10.1 / 2.90 / 4.60 | 0.1 | cell 14: AttributeError: 'DataTree' object has no attribute 'quantile' |
| time_series | Forecasting_with_structural_timeseries | X | X-upstream | 0/0/0 | - | 0/0 | 7.10 (error) | - / - / - | 0.0 | cell 7: TypeError: Model.add_coord() got an unexpected keyword argument 'mutable' |
| time_series | MvGaussianRandomWalk_demo | X | X-upstream | 1/0/0 (A) | - | 1/1 | 14.4 (error) | 6.47 / 4.57 / 5.99 | 0.1 | cell 20: ValueError: Keyword arguments ['axes'] have been passed as **kwargs but have no active aes |
| time_series | Time_Series_Generative_Graph | X | X-upstream | 0/0/0 | - | 0/0 | 6.59 (error) | - / - / - | 0.0 | cell 8: TypeError: sample_prior_predictive() got an unexpected keyword argument 'samples' |
| time_series | bayesian_var_model | X | X-upstream | 0/0/0 | - | 0/0 | 4.38 (error) | - / - / - | 0.0 | cell 1: ModuleNotFoundError: No module named 'pymc.sampling_jax' |
| time_series | longitudinal_models | X | X-upstream | 0/0/0 | - | 0/0 | 5.72 (error) | - / - / - | 0.0 | cell 16: AttributeError: 'DataTree' object has no attribute 'extend' |
| time_series | stochastic_volatility | X | X-upstream | 0/0/0 | - | 0/0 | 5.81 (error) | - / - / - | 0.0 | cell 12: ZeroDivisionError: division by zero |
| variational_inference | GLM-hierarchical-advi-minibatch | X | X-upstream | 0/0/0 | - | 0/0 | 3.96 (error) | - / - / - | 0.0 | cell 18: AttributeError: module 'pymc' has no attribute 'callbacks' |
| variational_inference | bayesian_neural_network_advi | C | - | 0/0/1 | - | 0/0 | 19.7 (est.) | 6.62 / - / - | 0.0 | - |
| variational_inference | empirical-approx-overview | A | - | 2/0/0 | - | 2/2 | 22.4 (est.) | 8.77 / 2.90 / - | 0.1 | - |
| variational_inference | pathfinder | X | X-upstream | 1/0/0 (A) | - | 1/1 | 8.20 (error) | 1.01 / 1.66 / 3.54 | 0.0 | cell 8: TypeError: list indices must be integers or slices, not str |
| variational_inference | variational_api_quickstart | A | timeout | 2/0/7 | - | 2/2 | 1260 (timeout) | 45.0 / 2.35 / 3.27 | 0.4+ | A cell timed out while it was being executed, after 1200 seconds. The message was: Cell ex |
