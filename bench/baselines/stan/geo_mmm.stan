// Region-level media mix model.
// Same model as bench/launch_models.py geo_mmm (large: G=50 regions, T=156 weeks,
// C=6 channels, L=12 adstock lags). Rows are (region, week) pairs, region-major:
// row r = (g - 1) * T + t.
data {
  int<lower=1> G;
  int<lower=1> T;
  int<lower=1> C;
  int<lower=1> L;
  array[C] matrix[G * T, L] xl;       // xl[c][r, l + 1]: spend on channel c, l weeks before row r
  matrix[T, 4] F;                     // seasonality regressors
  vector[T] trend;
  vector[G * T] y;
  array[G * T] int<lower=1, upper=G> gi;  // region of each row
  array[G * T] int<lower=1, upper=T> ti;  // week of each row
}
transformed data {
  vector[L] lags = linspaced_vector(L, 0, L - 1);
}
parameters {
  vector<lower=0, upper=1>[C] alpha;  // adstock decay
  vector<lower=0>[C] lam;             // saturation rate
  vector[C] beta_mu;
  vector<lower=0>[C] beta_sd;
  matrix[G, C] beta_z;
  real a_mu;
  real<lower=0> a_sd;
  vector[G] a_z;
  real slope;
  vector[4] gamma;
  real<lower=0> sigma;
}
model {
  vector[G * T] mu;
  {
    matrix[G, C] beta = exp(rep_matrix(beta_mu', G) + rep_matrix(beta_sd', G) .* beta_z);
    vector[G] a = a_mu + a_sd * a_z;
    vector[T] season = slope * trend + F * gamma;
    mu = a[gi] + season[ti];
    for (c in 1:C) {
      // geometric adstock weights alpha^l / sum(alpha^l), as exp(l * log(alpha)) in PyMC
      vector[L] w = exp(lags * log(alpha[c]));
      w /= sum(w);
      mu += beta[gi, c] .* tanh(0.5 * lam[c] * (xl[c] * w));
    }
  }
  alpha ~ beta(2, 2);
  lam ~ gamma(3, 3);
  beta_mu ~ normal(-1, 1);
  beta_sd ~ normal(0, 0.5);           // half-normal
  to_vector(beta_z) ~ std_normal();
  a_mu ~ normal(0, 2);
  a_sd ~ normal(0, 1);                // half-normal
  a_z ~ std_normal();
  slope ~ normal(0, 1);
  gamma ~ std_normal();
  sigma ~ normal(0, 1);               // half-normal
  y ~ normal(mu, sigma);
}
