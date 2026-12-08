// Robust regression with Student-t errors and free degrees of freedom.
// Same model as bench/phase4_sampling.py robust_regression (N=5000, K=3).
data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  vector[N] y;
}
parameters {
  real a;
  vector[K] b;
  real<lower=0> sigma;
  real<lower=0> nu;
}
model {
  a ~ normal(0, 5);
  b ~ normal(0, 2);
  sigma ~ normal(0, 2);               // half-normal through the lower bound
  nu ~ gamma(2, 0.1);                 // shape 2, rate 0.1, as PyMC's Gamma(alpha, beta)
  y ~ student_t(nu, a + X * b, sigma);
}
