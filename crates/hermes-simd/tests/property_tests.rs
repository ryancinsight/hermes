//! Property and fixed-input oracles for the dispatched reductions.
//!
//! `sum` and `dot` reorder additions across lanes, so the binary32 and binary64
//! kernels are compared with an `f64` reference under a forward-error bound
//! derived from the reduction depth, never under a tolerance relative to the
//! result. The `F16` properties at the end of this file keep the fixed
//! tolerance they had; `HERMES-F16-REDUCTION-ERROR-ORACLE` on the board owns
//! their derivation.
//!
//! Source (read for this change): the dot product `kappa = x^T y` of length
//! `n` evaluated left to right under the standard model `fl(a op b) =
//! (a op b)(1 + e)`, `|e| <= u`, satisfies `kappa_hat = x^T (I + Sigma) y`
//! with a diagonal `Sigma` whose entries are `theta_k`, `|theta_k| <= gamma_k`,
//! `gamma_k = k u / (1 - k u)` (Lemma 6.3.2.1, Definition 6.3.2.3 and equation
//! (6.3.3) of "Advanced Linear Algebra: Foundations to Frontiers", Chapter 6,
//! Subsection 6.3.2). Taking absolute values gives the forward bound
//! `|kappa_hat - kappa| <= gamma_n |x|^T |y|`: the error scales with the
//! majorant `sum |x_i y_i|`, not with the result, which cancellation can make
//! arbitrarily small. The same lemma bounds any evaluation order: a term that
//! passes through `d` roundings carries a factor `1 + theta_d`.
//!
//! Validity range: the standard model excludes underflow, so the bound holds
//! while every product and partial sum is normal or zero. The strategies draw
//! values of magnitude at most 1000, far from the subnormal range.

use eunomia::RealField;
use hermes_simd::{dot, elementwise_mul, sum, Scalar, SimdOps};
use hermes_simd_core::kernel::SimdStorage;
use hermes_simd_core::scalar::{FloatElement, NumericElement};
use proptest::prelude::*;

/// Widest vector register of any backend, in bytes: AVX-512, 64 lanes of `i8`
/// (`MAX_SIMD_LANES` in `hermes_simd_core::kernel::backend`).
const WIDEST_REGISTER_BYTES: usize = 64;

/// Roundings one multiply-add step can add to a term: a separate multiply and
/// add. A fused multiply-add rounds once, so this bounds both forms.
const ROUNDINGS_PER_MULTIPLY_ADD: usize = 2;

/// `gamma_k = k u / (1 - k u)` of Lemma 6.3.2.1.
fn gamma(k: usize, u: f64) -> f64 {
    let ku = f64::from_count(k) * u;
    assert!(ku < 1.0, "gamma_{k} is undefined: k u = {ku} >= 1");
    ku / (1.0 - ku)
}

/// Roundings on the longest path from an element of `n` to the result of the
/// dispatched `sum` or `dot`, for any backend (`SimdView::dot` in
/// `view/ops.rs`, `SimdView::reduce` in `view/reduce/fold.rs`):
///
/// - one lane stream rounds `ROUNDINGS_PER_MULTIPLY_ADD` per block, over at
///   most `n / (UNROLL * lanes)` unrolled blocks plus `UNROLL - 1` blocks of
///   the remainder loop, and `lanes >= ` the narrowest backend's lane count;
/// - the accumulators combine in `UNROLL - 1` additions;
/// - the horizontal reduction adds at most `lanes - 1` roundings to a term,
///   in the main stream or in the masked tail vector, with
///   `lanes <= WIDEST_REGISTER_BYTES / size_of::<T>()`; counting both is a
///   conservative upper bound;
/// - the tail joins the result in one addition.
fn kernel_rounding_depth<T>(n: usize) -> usize
where
    T: SimdOps + RealField,
    Scalar: SimdStorage<T>,
{
    let unroll = <Scalar as SimdStorage<T>>::UNROLL_FACTOR;
    let narrowest_lanes = <Scalar as SimdStorage<T>>::LANE_COUNT;
    let blocks = n / (unroll * narrowest_lanes) + (unroll - 1);
    let widest_lanes = WIDEST_REGISTER_BYTES / size_of::<T>();
    ROUNDINGS_PER_MULTIPLY_ADD * blocks + (unroll - 1) + 2 * (widest_lanes - 1) + 1
}

/// Largest admissible `|kernel - exact|` plus `|reference - exact|` for `n`
/// terms with majorant `sum |x_i y_i|`: the kernel rounds in `T` along
/// `kernel_rounding_depth` with unit roundoff bounded by `T::EPSILON` (twice
/// the round-to-nearest unit roundoff), the `f64` reference sums left to right
/// in `n`.
fn forward_error_tolerance<T>(n: usize, majorant: f64) -> f64
where
    T: SimdOps + RealField,
    Scalar: SimdStorage<T>,
{
    let kernel = gamma(kernel_rounding_depth::<T>(n), T::EPSILON.to_f64());
    let reference = gamma(n, f64::EPSILON);
    (kernel + reference) * majorant
}

/// Whether `actual` is within the forward-error tolerance of `reference`.
fn within_forward_error<T>(actual: T, reference: f64, n: usize, majorant: f64) -> bool
where
    T: SimdOps + RealField,
    Scalar: SimdStorage<T>,
{
    (actual.to_f64() - reference).abs() <= forward_error_tolerance::<T>(n, majorant)
}

/// Left-to-right `f64` sum of the widened products and their majorant.
fn wide_dot<T: NumericElement>(a: &[T], b: &[T]) -> (f64, f64) {
    a.iter()
        .zip(b)
        .fold((0.0, 0.0), |(total, majorant), (&x, &y)| {
            let product = x.to_f64() * y.to_f64();
            (total + product, majorant + product.abs())
        })
}

/// Left-to-right `f64` sum of the widened elements and their majorant.
fn wide_sum<T: NumericElement>(data: &[T]) -> (f64, f64) {
    data.iter().fold((0.0, 0.0), |(total, majorant), &x| {
        (total + x.to_f64(), majorant + x.to_f64().abs())
    })
}

macro_rules! reduction_properties {
    ($module:ident, $t:ty) => {
        mod $module {
            use super::*;

            fn operand_pairs() -> impl Strategy<Value = (Vec<$t>, Vec<$t>)> {
                let range = <$t>::from(-100i16)..<$t>::from(100i16);
                prop::collection::vec(range.clone(), 0..500).prop_flat_map(move |a| {
                    let len = a.len();
                    (Just(a), prop::collection::vec(range.clone(), len))
                })
            }

            proptest! {
                #[test]
                fn prop_sum_within_forward_error(
                    data in prop::collection::vec(<$t>::from(-1000i16)..<$t>::from(1000i16), 0..500),
                ) {
                    let (reference, majorant) = wide_sum(&data);
                    let actual = sum::<$t>(&data);
                    prop_assert!(
                        within_forward_error(actual, reference, data.len(), majorant),
                        "sum {actual:?} against {reference} for n = {}, majorant {majorant}",
                        data.len(),
                    );
                }

                #[test]
                fn prop_dot_within_forward_error((a, b) in operand_pairs()) {
                    let (reference, majorant) = wide_dot(&a, &b);
                    let actual = dot::<$t>(&a, &b).unwrap();
                    prop_assert!(
                        within_forward_error(actual, reference, a.len(), majorant),
                        "dot {actual:?} against {reference} for n = {}, majorant {majorant}",
                        a.len(),
                    );
                }

                /// One correctly rounded multiplication per element on both sides, so
                /// the results are equal bit for bit and no tolerance applies.
                #[test]
                fn prop_elementwise_mul_equals_the_rounded_product((a, b) in operand_pairs()) {
                    let mut actual = vec![<$t>::from(0i16); a.len()];
                    elementwise_mul::<$t>(&a, &b, &mut actual).unwrap();
                    let expected: Vec<$t> = a.iter().zip(&b).map(|(&x, &y)| x * y).collect();
                    prop_assert_eq!(actual, expected);
                }
            }
        }
    };
}

reduction_properties!(binary32, f32);
reduction_properties!(binary64, f64);

/// Dots and sums of ones: every partial sum is an integer below `2^p`, so every
/// evaluation order is exact and the result equals the count, with a ragged
/// tail on every backend (1003 is not a multiple of 4, 8 or 16).
fn ones_reduce_exactly<T>()
where
    T: SimdOps + RealField,
{
    let ones = vec![T::ONE; 1003];
    assert_eq!(dot::<T>(&ones, &ones).unwrap(), T::from_count(1003));
    assert_eq!(sum::<T>(&ones), T::from_count(1003));
}

/// Terms `+2^p, +1, -2^p, +1` repeated against ones, where `2^p` is the first
/// power of two that absorbs a unit (`2^p + 1` rounds to `2^p` with ties to
/// even): the exact dot is `2` per quartet. Summed left to right in `T`, the
/// unit carried into each `+2^p` is lost and the sequential result is `1`
/// where the exact one is `n / 2`.
fn cancellation_fixture<T>(n: usize) -> (Vec<T>, Vec<T>)
where
    T: SimdOps + RealField,
{
    let mut high = T::ONE;
    while high + T::ONE != high {
        high = high + high;
    }
    let quartet = [high, T::ONE, T::ZERO - high, T::ONE];
    let a: Vec<T> = quartet.iter().copied().cycle().take(n).collect();
    (a, vec![T::ONE; n])
}

fn cancellation_fixture_stays_within_forward_error<T>()
where
    T: SimdOps + RealField,
    Scalar: SimdStorage<T>,
{
    let n = 64;
    let (a, b) = cancellation_fixture::<T>(n);
    let (_, majorant) = wide_dot(&a, &b);
    let exact = f64::from_count(n / 2);
    let sequential = a
        .iter()
        .zip(&b)
        .fold(T::ZERO, |total, (&x, &y)| total + x * y);
    assert_eq!(
        sequential,
        T::ONE,
        "ties-to-even drops the unit after `2^p`"
    );
    assert!(within_forward_error(sequential, exact, n, majorant));
    assert!(within_forward_error(
        dot::<T>(&a, &b).unwrap(),
        exact,
        n,
        majorant
    ));
}

/// Losing three elements of `1003` and flipping the sign of three more moves
/// the result by `6`, far outside the bound on this majorant for either
/// format; the exact count is inside it.
fn forward_error_tolerance_rejects_a_flipped_tail<T>()
where
    T: SimdOps + RealField,
    Scalar: SimdStorage<T>,
{
    let n = 1003;
    let exact = f64::from_count(n);
    assert!(!within_forward_error(T::from_count(n - 6), exact, n, exact));
    assert!(within_forward_error(T::from_count(n), exact, n, exact));
}

#[test]
fn test_reduction_fixtures_match_the_exact_sums() {
    ones_reduce_exactly::<f32>();
    ones_reduce_exactly::<f64>();
    cancellation_fixture_stays_within_forward_error::<f32>();
    cancellation_fixture_stays_within_forward_error::<f64>();
    forward_error_tolerance_rejects_a_flipped_tail::<f32>();
    forward_error_tolerance_rejects_a_flipped_tail::<f64>();
}

/// Fixed tolerance of the `F16` properties, not derived from a rounding
/// bound; `HERMES-F16-REDUCTION-ERROR-ORACLE` replaces it.
fn approx_eq_f16(x: eunomia::F16, y: eunomia::F16) -> bool {
    let x_f32 = x.to_f32();
    let y_f32 = y.to_f32();
    if x_f32.is_nan() && y_f32.is_nan() {
        return true;
    }
    if x_f32.is_infinite() && y_f32.is_infinite() {
        return x_f32.is_sign_positive() == y_f32.is_sign_positive();
    }
    let abs_diff = (x_f32 - y_f32).abs();
    if abs_diff < 6.0e-1 {
        return true;
    }
    let norm = x_f32.abs().max(y_f32.abs());
    norm > 0.0 && (abs_diff / norm) < 2.0e-1
}

proptest! {
    #[test]
    fn prop_sum_f16(ref_data in prop::collection::vec(-10.0f32..10.0f32, 0..100)) {
        let f16_data: Vec<eunomia::F16> = ref_data.iter().map(|&x| eunomia::F16::from_f32(x)).collect();
        let actual = sum::<eunomia::F16>(&f16_data);
        let expected = f16_data.iter().copied().fold(eunomia::F16::ZERO, |acc, x| acc + x);
        prop_assert!(approx_eq_f16(actual, expected), "f16 sum mismatch: actual = {:?}, expected = {:?}", actual, expected);
    }

    #[test]
    fn prop_dot_f16(
        (a, b) in prop::collection::vec(-5.0f32..5.0f32, 0..100)
            .prop_flat_map(|v| {
                let len = v.len();
                (Just(v), prop::collection::vec(-5.0f32..5.0f32, len))
            })
    ) {
        let f16_a: Vec<eunomia::F16> = a.iter().map(|&x| eunomia::F16::from_f32(x)).collect();
        let f16_b: Vec<eunomia::F16> = b.iter().map(|&x| eunomia::F16::from_f32(x)).collect();
        let actual = dot::<eunomia::F16>(&f16_a, &f16_b).unwrap();
        let expected = f16_a.iter().zip(f16_b.iter()).map(|(&x, &y)| x * y).fold(eunomia::F16::ZERO, |acc, x| acc + x);
        prop_assert!(approx_eq_f16(actual, expected), "f16 dot mismatch: actual = {:?}, expected = {:?}", actual, expected);
    }

    #[test]
    fn prop_mul_f16(
        (a, b) in prop::collection::vec(-10.0f32..10.0f32, 0..100)
            .prop_flat_map(|v| {
                let len = v.len();
                (Just(v), prop::collection::vec(-10.0f32..10.0f32, len))
            })
    ) {
        let f16_a: Vec<eunomia::F16> = a.iter().map(|&x| eunomia::F16::from_f32(x)).collect();
        let f16_b: Vec<eunomia::F16> = b.iter().map(|&x| eunomia::F16::from_f32(x)).collect();
        let mut actual = vec![eunomia::F16::ZERO; f16_a.len()];
        let mut expected = vec![eunomia::F16::ZERO; f16_a.len()];
        elementwise_mul::<eunomia::F16>(&f16_a, &f16_b, &mut actual).unwrap();
        for i in 0..f16_a.len() {
            expected[i] = f16_a[i] * f16_b[i];
        }
        for i in 0..f16_a.len() {
            prop_assert!(approx_eq_f16(actual[i], expected[i]), "f16 mul mismatch at {}: actual = {:?}, expected = {:?}", i, actual[i], expected[i]);
        }
    }
}
