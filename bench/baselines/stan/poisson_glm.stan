// Poisson regression with a log link.
// Same model as bench/phase4_sampling.py poisson_glm (N=10k, K=5) and
// bench/launch_models.py poisson_glm (large: N=1M, K=10).
data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  array[N] int<lower=0> y;
}
parameters {
  real a;
  vector[K] b;
}
model {
  a ~ normal(0, 2);
  b ~ normal(0, 1);
  y ~ poisson_log_glm(X, a, b);
}
