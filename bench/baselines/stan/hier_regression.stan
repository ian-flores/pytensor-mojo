// Hierarchical (varying-intercept) linear regression, centered.
// Same model as pytensor_mojo/hlr_ref.py build_model (N=10k, G=20, K=5) and
// bench/launch_models.py hier_regression (large: N=1M, G=200, K=10).
data {
  int<lower=1> N;
  int<lower=1> G;
  int<lower=1> K;
  matrix[N, K] X;
  vector[N] y;
  array[N] int<lower=1, upper=G> g;   // 1-based group of each row
}
parameters {
  real mu_a;
  real<lower=0> sigma_a;
  vector[G] a;
  vector[K] beta;
  real<lower=0> sigma;
}
model {
  mu_a ~ normal(0, 5);
  sigma_a ~ normal(0, 2.5);           // half-normal through the lower bound
  a ~ normal(mu_a, sigma_a);
  beta ~ normal(0, 2);
  sigma ~ normal(0, 1);               // half-normal
  y ~ normal_id_glm(X, a[g], beta, sigma);
}
