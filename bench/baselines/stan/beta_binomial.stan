// Hierarchical Beta-Binomial.
// Same model as bench/phase4_sampling.py beta_binomial (G=200).
data {
  int<lower=1> G;
  array[G] int<lower=0> n;
  array[G] int<lower=0> y;
}
parameters {
  real<lower=0, upper=1> mu;
  real<lower=0> kappa;
  vector<lower=0, upper=1>[G] theta;
}
model {
  mu ~ beta(2, 2);
  kappa ~ gamma(2, 0.05);             // shape 2, rate 0.05
  theta ~ beta(mu * kappa, (1 - mu) * kappa);
  y ~ binomial(n, theta);
}
