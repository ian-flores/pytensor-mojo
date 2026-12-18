//! A guard on nuts-rs's gradient-based diagonal mass-matrix estimate (issue #29).
//!
//! nuts-rs (as nutpie) estimates each diagonal mass-matrix entry during warmup as
//! `sqrt(var(draws) / var(gradients))`. On a coordinate whose log density has a flat
//! exponential tail (a log-scale rate under a `Gamma(0.01, 0.01)` prior with no events), the
//! gradient is constant to machine precision over much of the posterior, `var(gradients)`
//! is zero or close to it, and the estimate runs to 1e9 times the draw variance or to
//! nuts-rs's clamp of 1e20. The step size then collapses and the chains stop moving.
//!
//! The estimate can be checked without knowing the model: for any density whose boundary
//! terms vanish, integration by parts gives `cov(x_i, d logp / d x_i) = -1`, so by
//! Cauchy-Schwarz `var(x_i) * var(g_i) >= 1`, and the gradient-based estimate
//! `sqrt(var(x) / var(g))` is at most the draw variance `var(x)`. A window in which it exceeds
//! the draw variance by orders of magnitude has not seen the gradient vary and cannot be
//! trusted.
//!
//! The guard: once a mass-matrix update of a chain, from a window of at least
//! [`MIN_COUNT`] draws, has a coordinate whose gradient-based variance exceeds its draw
//! variance by more than the guard ratio ([`DEFAULT_GUARD_RATIO`]), that chain uses the
//! draw-based estimate `var(x)` (nutpie's `draw_diag`, PyMC's and Stan's estimate), for all
//! coordinates, from that update to the end of warmup. Switching only the offending
//! coordinates, or only for one update, was tried on `survival_analysis` and mixes worse.
//! Until it fires, the guard only reads; a chain where it never fires samples exactly as
//! without it, bit for bit.
//!
//! nuts-rs keeps its adaptation strategies crate-private and its `Settings` trait sealed, so
//! the guard cannot be a custom adaptation strategy. It wraps the [`Math`] backend instead:
//! [`GuardedMath`] forwards every operation to [`CpuMath`] unchanged and only intercepts
//! `array_update_var_inv_std_draw_grad`, which nuts-rs calls solely from the diagonal
//! adaptation's update, and answers it with `array_update_var_inv_std_draw` (the draw-only
//! update nuts-rs itself does for `use_grad_based_estimate = false`) after a fallback.
//!
//! The draw variance needs the window's sample count, which nuts-rs does not pass to that
//! call. `array_update_variance` receives `1 / count` for each running estimator, so the
//! wrapper records it per variance buffer (keyed by its heap address, which stays put when
//! nuts-rs moves the estimator) and looks it up when the estimate is formed.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use faer::{Col, Mat};
use nuts_rs::{CpuLogpFunc, CpuMath, CpuMathError, HasDims, Math, Value};
use rand::Rng;
use serde::Serialize;

/// Default guard ratio: a chain falls back to the draw-based estimate when an update's
/// gradient-based variance exceeds the draw variance by this factor in some coordinate. In
/// the population the factor is at most 1. On the PyMC example gallery's tier-A calls the
/// largest factor in a window of 10 or more draws is 3.1e4 where the estimate is sound
/// (`HSGP-Boundary-Conditions`; 3.6e3 on the next model), and 7.5e9 to infinity at the onset of the blow-up in `survival_analysis` (issue #29).
pub const DEFAULT_GUARD_RATIO: f64 = 1e6;

/// Windows with fewer draws are not judged: in the first window of warmup the chain has
/// hardly moved, and a Gaussian's ratio reaches 7e3 there although its gradient-based
/// estimate is exact. nuts-rs's early windows hold 10 draws.
pub const MIN_COUNT: f64 = 10.0;

/// What the guard saw in one run, summed over chains.
#[derive(Clone, Debug, Default, Serialize)]
pub struct GuardStats {
    /// Guard ratio in use; `None` when the guard is off.
    pub threshold: Option<f64>,
    /// Chains that fell back to the draw-based estimate.
    pub fallback_chains: u64,
    /// Mass-matrix updates done with the draw-based estimate after a fallback.
    pub fallback_updates: u64,
    /// Mass-matrix updates seen.
    pub updates: u64,
    /// Largest gradient-based / draw variance ratio over the judged updates (windows of at
    /// least [`MIN_COUNT`] draws, before any fallback) and all coordinates. Infinite (JSON
    /// `null`) when a window's gradient was exactly constant in some coordinate.
    pub max_ratio: f64,
}

impl GuardStats {
    pub fn triggered(&self) -> bool {
        self.fallback_chains > 0
    }
}

/// Shared between the chains of one run; touched once per mass-matrix update.
pub type SharedGuardStats = Arc<Mutex<GuardStats>>;

/// [`CpuMath`] with the guard on the gradient-based diagonal estimate (see the module docs).
pub struct GuardedMath<F: CpuLogpFunc> {
    inner: CpuMath<F>,
    /// `None`: forward unchanged (the guard is off).
    threshold: Option<f64>,
    /// Heap address of a running-variance buffer -> `1 / count` at its last update.
    scales: HashMap<usize, f64>,
    /// This chain uses the draw-based estimate for the rest of warmup.
    fell_back: bool,
    stats: SharedGuardStats,
    // Each NUTS-within-Gibbs transition starts a fresh conditional trajectory.
    // Its metric must not be re-initialized from the starting point's gradient.
    fixed_std: Option<Arc<[f64]>>,
}

impl<F: CpuLogpFunc> GuardedMath<F> {
    pub fn new(inner: CpuMath<F>, threshold: Option<f64>, stats: SharedGuardStats) -> Self {
        if let Some(t) = threshold {
            assert!(t >= 1.0, "guard ratio must be >= 1");
        }
        Self {
            inner,
            threshold,
            scales: HashMap::new(),
            fell_back: false,
            stats,
            fixed_std: None,
        }
    }

    pub(crate) fn with_fixed_std(mut self, std: Arc<[f64]>) -> Self {
        self.fixed_std = Some(std);
        self
    }

    /// nuts-rs's draw-only update (as with `use_grad_based_estimate = false`). Counts it in
    /// `fallback_updates` only; the caller counts it in `updates`, once.
    fn draw_estimate(
        &mut self,
        inv_std: &mut Col<f64>,
        std: &mut Col<f64>,
        draw_var: &Col<f64>,
        scale: f64,
        fill_invalid: Option<f64>,
        clamp: (f64, f64),
    ) {
        self.inner.array_update_var_inv_std_draw(
            inv_std,
            std,
            draw_var,
            scale,
            fill_invalid,
            clamp,
        );
        self.stats.lock().expect("guard stats").fallback_updates += 1;
    }
}

/// Largest gradient-based / draw variance ratio over coordinates. Both inputs are sums of
/// squares over the same draws; nuts-rs's draw-only variance is `draw_var * scale`. An
/// exactly constant gradient gives infinity.
fn max_ratio(draw_var: &[f64], grad_var: &[f64], scale: f64) -> f64 {
    let mut worst = 0f64;
    for (&dv, &gv) in draw_var.iter().zip(grad_var) {
        let draw_est = dv * scale;
        let grad_est = (dv / gv).sqrt();
        if draw_est.is_finite() && draw_est > 0.0 && !grad_est.is_nan() {
            worst = worst.max(grad_est / draw_est);
        }
    }
    worst
}

fn key(v: &Col<f64>) -> usize {
    v.as_ptr() as usize
}

fn slice(v: &Col<f64>) -> &[f64] {
    v.try_as_col_major().expect("contiguous").as_slice()
}

impl<F: CpuLogpFunc> HasDims for GuardedMath<F> {
    fn dim_sizes(&self) -> HashMap<String, u64> {
        self.inner.dim_sizes()
    }

    fn coords(&self) -> HashMap<String, Value> {
        self.inner.coords()
    }
}

impl<F: CpuLogpFunc<ExpandedVector = Vec<f64>>> Math for GuardedMath<F> {
    type Vector = Col<f64>;
    type EigVectors = Mat<f64>;
    type EigValues = Col<f64>;
    type LogpErr = F::LogpError;
    type Err = CpuMathError;
    type FlowParameters = F::FlowParameters;
    type ExpandedVector = Vec<f64>;

    fn new_array(&mut self) -> Self::Vector {
        self.inner.new_array()
    }

    fn copy_array(&mut self, array: &Self::Vector) -> Self::Vector {
        self.inner.copy_array(array)
    }

    fn new_eig_vectors<'a>(
        &'a mut self,
        vals: impl ExactSizeIterator<Item = &'a [f64]>,
    ) -> Self::EigVectors {
        self.inner.new_eig_vectors(vals)
    }

    fn new_eig_values(&mut self, vals: &[f64]) -> Self::EigValues {
        self.inner.new_eig_values(vals)
    }

    fn logp_array(
        &mut self,
        position: &Self::Vector,
        gradient: &mut Self::Vector,
    ) -> Result<f64, Self::LogpErr> {
        self.inner.logp_array(position, gradient)
    }

    fn logp(&mut self, position: &[f64], gradient: &mut [f64]) -> Result<f64, Self::LogpErr> {
        self.inner.logp(position, gradient)
    }

    fn init_position<R: Rng + ?Sized>(
        &mut self,
        rng: &mut R,
        position: &mut Self::Vector,
        gradient: &mut Self::Vector,
    ) -> Result<f64, Self::LogpErr> {
        self.inner.init_position(rng, position, gradient)
    }

    /// The draw itself, as `CpuMath` with an identity `expand_vector` (the only kind used here).
    fn expand_vector<R: Rng + ?Sized>(
        &mut self,
        _rng: &mut R,
        array: &Self::Vector,
    ) -> Result<Self::ExpandedVector, Self::Err> {
        Ok(slice(array).to_vec())
    }

    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn vector_coord(&self) -> Option<Value> {
        self.inner.vector_coord()
    }

    fn scalar_prods3(
        &mut self,
        positive1: &Self::Vector,
        negative1: &Self::Vector,
        positive2: &Self::Vector,
        x: &Self::Vector,
        y: &Self::Vector,
    ) -> (f64, f64) {
        self.inner
            .scalar_prods3(positive1, negative1, positive2, x, y)
    }

    fn scalar_prods2(
        &mut self,
        positive1: &Self::Vector,
        positive2: &Self::Vector,
        x: &Self::Vector,
        y: &Self::Vector,
    ) -> (f64, f64) {
        self.inner.scalar_prods2(positive1, positive2, x, y)
    }

    fn sq_norm_sum(&mut self, x: &Self::Vector, y: &Self::Vector) -> f64 {
        self.inner.sq_norm_sum(x, y)
    }

    fn read_from_slice(&mut self, dest: &mut Self::Vector, source: &[f64]) {
        self.inner.read_from_slice(dest, source)
    }

    fn write_to_slice(&mut self, source: &Self::Vector, dest: &mut [f64]) {
        self.inner.write_to_slice(source, dest)
    }

    fn eigs_as_array(&mut self, source: &Self::EigValues) -> Box<[f64]> {
        self.inner.eigs_as_array(source)
    }

    fn copy_into(&mut self, array: &Self::Vector, dest: &mut Self::Vector) {
        self.inner.copy_into(array, dest)
    }

    fn axpy_out(&mut self, x: &Self::Vector, y: &Self::Vector, a: f64, out: &mut Self::Vector) {
        self.inner.axpy_out(x, y, a, out)
    }

    fn axpy(&mut self, x: &Self::Vector, y: &mut Self::Vector, a: f64) {
        self.inner.axpy(x, y, a)
    }

    fn box_array(&mut self, array: &Self::Vector) -> Box<[f64]> {
        self.inner.box_array(array)
    }

    fn array_sum_ln(&mut self, array: &Self::Vector) -> f64 {
        self.inner.array_sum_ln(array)
    }

    fn fill_array(&mut self, array: &mut Self::Vector, val: f64) {
        self.inner.fill_array(array, val)
    }

    fn array_all_finite(&mut self, array: &Self::Vector) -> bool {
        self.inner.array_all_finite(array)
    }

    fn array_all_finite_and_nonzero(&mut self, array: &Self::Vector) -> bool {
        self.inner.array_all_finite_and_nonzero(array)
    }

    fn array_mult(
        &mut self,
        array1: &Self::Vector,
        array2: &Self::Vector,
        dest: &mut Self::Vector,
    ) {
        self.inner.array_mult(array1, array2, dest)
    }

    fn array_mult_inplace(&mut self, array1: &mut Self::Vector, array2: &Self::Vector) {
        self.inner.array_mult_inplace(array1, array2)
    }

    fn array_recip(&mut self, array: &Self::Vector, dest: &mut Self::Vector) {
        self.inner.array_recip(array, dest)
    }

    fn apply_lowrank_transform(
        &mut self,
        vecs: &Self::EigVectors,
        vals: &Self::EigValues,
        rhs: &Self::Vector,
        dest: &mut Self::Vector,
    ) {
        self.inner.apply_lowrank_transform(vecs, vals, rhs, dest)
    }

    fn apply_lowrank_transform_inplace(
        &mut self,
        vecs: &Self::EigVectors,
        vals: &Self::EigValues,
        rhs_and_dest: &mut Self::Vector,
    ) {
        self.inner
            .apply_lowrank_transform_inplace(vecs, vals, rhs_and_dest)
    }

    fn array_mult_eigs(
        &mut self,
        stds: &Self::Vector,
        rhs: &Self::Vector,
        dest: &mut Self::Vector,
        vecs: &Self::EigVectors,
        vals: &Self::EigValues,
    ) {
        self.inner.array_mult_eigs(stds, rhs, dest, vecs, vals)
    }

    fn std_norm_flow(
        &mut self,
        pos: &Self::Vector,
        pos_out: &mut Self::Vector,
        vel: &mut Self::Vector,
        epsilon: f64,
    ) {
        self.inner.std_norm_flow(pos, pos_out, vel, epsilon)
    }

    fn std_norm_grad_flow(
        &mut self,
        pos: &Self::Vector,
        grad: &Self::Vector,
        vel: &Self::Vector,
        vel_out: &mut Self::Vector,
        epsilon: f64,
    ) {
        self.inner
            .std_norm_grad_flow(pos, grad, vel, vel_out, epsilon)
    }

    fn std_norm_grad_flow_inplace(
        &mut self,
        pos: &Self::Vector,
        grad: &Self::Vector,
        vel: &mut Self::Vector,
        epsilon: f64,
    ) {
        self.inner
            .std_norm_grad_flow_inplace(pos, grad, vel, epsilon)
    }

    fn array_normalize(&mut self, v: &mut Self::Vector) {
        self.inner.array_normalize(v)
    }

    fn esh_momentum_update(
        &mut self,
        grad: &Self::Vector,
        mom: &mut Self::Vector,
        step: f64,
    ) -> f64 {
        self.inner.esh_momentum_update(grad, mom, step)
    }

    fn array_vector_dot(&mut self, array1: &Self::Vector, array2: &Self::Vector) -> f64 {
        self.inner.array_vector_dot(array1, array2)
    }

    fn array_gaussian<R: Rng + ?Sized>(
        &mut self,
        rng: &mut R,
        dest: &mut Self::Vector,
        stds: &Self::Vector,
    ) {
        self.inner.array_gaussian(rng, dest, stds)
    }

    fn array_gaussian_eigs<R: Rng + ?Sized>(
        &mut self,
        rng: &mut R,
        dest: &mut Self::Vector,
        scale: &Self::Vector,
        vals: &Self::EigValues,
        vecs: &Self::EigVectors,
    ) {
        self.inner.array_gaussian_eigs(rng, dest, scale, vals, vecs)
    }

    fn array_update_variance(
        &mut self,
        mean: &mut Self::Vector,
        variance: &mut Self::Vector,
        value: &Self::Vector,
        diff_scale: f64,
    ) {
        if self.threshold.is_some() {
            self.scales.insert(key(variance), diff_scale);
        }
        self.inner
            .array_update_variance(mean, variance, value, diff_scale)
    }

    fn array_update_var_inv_std_draw(
        &mut self,
        inv_std: &mut Self::Vector,
        std: &mut Self::Vector,
        draw_var: &Self::Vector,
        scale: f64,
        fill_invalid: Option<f64>,
        clamp: (f64, f64),
    ) {
        self.inner
            .array_update_var_inv_std_draw(inv_std, std, draw_var, scale, fill_invalid, clamp)
    }

    fn array_update_var_inv_std_draw_grad(
        &mut self,
        inv_std: &mut Self::Vector,
        std: &mut Self::Vector,
        draw_var: &Self::Vector,
        grad_var: &Self::Vector,
        fill_invalid: Option<f64>,
        clamp: (f64, f64),
    ) {
        let Some(threshold) = self.threshold else {
            self.inner.array_update_var_inv_std_draw_grad(
                inv_std,
                std,
                draw_var,
                grad_var,
                fill_invalid,
                clamp,
            );
            return;
        };
        // The draw and gradient estimators are updated together, so they share the count.
        let scale = self.scales.get(&key(draw_var)).copied();
        if let (true, Some(scale)) = (self.fell_back, scale) {
            self.stats.lock().expect("guard stats").updates += 1;
            self.draw_estimate(inv_std, std, draw_var, scale, fill_invalid, clamp);
            return;
        }
        let mut ratio = 0f64;
        if let Some(scale) = scale
            && (1.0 / scale).round() >= MIN_COUNT
        {
            ratio = max_ratio(slice(draw_var), slice(grad_var), scale);
        }
        let mut st = self.stats.lock().expect("guard stats");
        st.updates += 1;
        st.max_ratio = st.max_ratio.max(ratio);
        if let (true, Some(scale)) = (ratio > threshold, scale) {
            st.fallback_chains += 1;
            drop(st);
            self.fell_back = true;
            self.draw_estimate(inv_std, std, draw_var, scale, fill_invalid, clamp);
        } else {
            drop(st);
            self.inner.array_update_var_inv_std_draw_grad(
                inv_std,
                std,
                draw_var,
                grad_var,
                fill_invalid,
                clamp,
            );
        }
    }

    fn array_update_var_inv_std_grad(
        &mut self,
        inv_std: &mut Self::Vector,
        std: &mut Self::Vector,
        gradient: &Self::Vector,
        fill_invalid: f64,
        clamp: (f64, f64),
    ) {
        if let Some(scale) = &self.fixed_std {
            self.inner.read_from_slice(std, scale);
            self.inner.array_recip(std, inv_std);
        } else {
            self.inner
                .array_update_var_inv_std_grad(inv_std, std, gradient, fill_invalid, clamp)
        }
    }

    fn inv_transform_normalize(
        &mut self,
        params: &Self::FlowParameters,
        untransformed_position: &Self::Vector,
        untransformed_gradient: &Self::Vector,
        transformed_position: &mut Self::Vector,
        transformed_gradient: &mut Self::Vector,
    ) -> Result<f64, Self::LogpErr> {
        self.inner.inv_transform_normalize(
            params,
            untransformed_position,
            untransformed_gradient,
            transformed_position,
            transformed_gradient,
        )
    }

    fn init_from_untransformed_position(
        &mut self,
        params: &Self::FlowParameters,
        untransformed_position: &Self::Vector,
        untransformed_gradient: &mut Self::Vector,
        transformed_position: &mut Self::Vector,
        transformed_gradient: &mut Self::Vector,
    ) -> Result<(f64, f64), Self::LogpErr> {
        self.inner.init_from_untransformed_position(
            params,
            untransformed_position,
            untransformed_gradient,
            transformed_position,
            transformed_gradient,
        )
    }

    fn init_from_transformed_position(
        &mut self,
        params: &Self::FlowParameters,
        untransformed_position: &mut Self::Vector,
        untransformed_gradient: &mut Self::Vector,
        transformed_position: &Self::Vector,
        transformed_gradient: &mut Self::Vector,
    ) -> Result<(f64, f64), Self::LogpErr> {
        self.inner.init_from_transformed_position(
            params,
            untransformed_position,
            untransformed_gradient,
            transformed_position,
            transformed_gradient,
        )
    }

    fn update_transformation<'a, R: Rng + ?Sized>(
        &'a mut self,
        rng: &mut R,
        untransformed_positions: impl ExactSizeIterator<Item = &'a Self::Vector>,
        untransformed_gradients: impl ExactSizeIterator<Item = &'a Self::Vector>,
        untransformed_logps: impl ExactSizeIterator<Item = &'a f64>,
        params: &'a mut Self::FlowParameters,
    ) -> Result<(), Self::LogpErr> {
        self.inner.update_transformation(
            rng,
            untransformed_positions,
            untransformed_gradients,
            untransformed_logps,
            params,
        )
    }

    fn new_transformation<R: Rng + ?Sized>(
        &mut self,
        rng: &mut R,
        dim: usize,
        chain: u64,
    ) -> Result<Self::FlowParameters, Self::LogpErr> {
        self.inner.new_transformation(rng, dim, chain)
    }

    fn init_transformation<R: Rng + ?Sized>(
        &mut self,
        rng: &mut R,
        untransformed_position: &Self::Vector,
        untransformed_gradient: &Self::Vector,
        chain: u64,
    ) -> Result<Self::FlowParameters, Self::LogpErr> {
        self.inner
            .init_transformation(rng, untransformed_position, untransformed_gradient, chain)
    }

    fn transformation_id(&self, params: &Self::FlowParameters) -> Result<i64, Self::LogpErr> {
        self.inner.transformation_id(params)
    }
}
