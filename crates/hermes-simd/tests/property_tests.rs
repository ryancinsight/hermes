//! Property and fixed-input oracles for the dispatched reductions.
//!
//! `sum` and `dot` reorder additions across lanes, so they are compared with a
//! wider-precision reference under a forward-error bound derived from the
//! reduction depth, never under a tolerance relative to the result.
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

use hermes_simd::{dot, elementwise_mul, sum, Scalar, SimdOps};
use hermes_simd_core::kernel::SimdStorage;
use proptest::prelude::*;

/// Widest vector register of any backend, in bytes: AVX-512, 64 lanes of `i8`
/// (`MAX_SIMD_LANES` in `hermes_simd_core::kernel::backend`).
const WIDEST_REGISTER_BYTES: usize = 64;

/// Roundings one multiply-add step can add to a term: a separate multiply and
/// add. A fused multiply-add rounds once, so this bounds both forms.
const ROUNDINGS_PER_MULTIPLY_ADD: usize = 2;

/// Floating-point element of the dispatched reductions.
trait Real: SimdOps + Copy + PartialEq + core::fmt::Debug + core::ops::Mul<Output = Self> {
    /// Lanes of the narrowest backend register (the emulated `Scalar` one).
    const NARROWEST_LANES: usize;
    /// Accumulators per unrolled block, shared by every backend.
    const UNROLL: usize;
    /// Mantissa digits `p`: products of two powers of two with exponents
    /// summing to `p` are exact and begin to lose low bits when summed.
    const DIGITS: u32;
    /// `EPSILON`, twice the round-to-nearest unit roundoff `2^-p` and so an
    /// admissible `u` for the standard model.
    fn rounding_bound() -> f64;
    /// Exact conversion to `f64`.
    fn widen(self) -> f64;
    /// Exact conversion from a small integer.
    fn from_small(value: i16) -> Self;
}

macro_rules! impl_real {
    ($t:ty, $widen:expr) => {
        impl Real for $t {
            const NARROWEST_LANES: usize = <Scalar as SimdStorage<$t>>::LANE_COUNT;
            const UNROLL: usize = <Scalar as SimdStorage<$t>>::UNROLL_FACTOR;
            const DIGITS: u32 = <$t>::MANTISSA_DIGITS;
            fn rounding_bound() -> f64 {
                $widen(<$t>::EPSILON)
            }
            fn widen(self) -> f64 {
                $widen(self)
            }
            fn from_small(value: i16) -> Self {
                <$t>::from(value)
            }
        }
    };
}

impl_real!(f32, f64::from);
impl_real!(f64, core::convert::identity);

/// Operand count as `f64`; counts stay below `u32::MAX`.
fn count(k: usize) -> f64 {
    f64::from(u32::try_from(k).expect("invariant: operand counts stay below u32::MAX"))
}

/// `gamma_k = k u / (1 - k u)` of Lemma 6.3.2.1.
fn gamma(k: usize, u: f64) -> f64 {
    let ku = count(k) * u;
    assert!(ku < 1.0, "gamma_{k} is undefined: k u = {ku} >= 1");
    ku / (1.0 - ku)
}

/// Roundings on the longest path from an element of `n` to the result of the
/// dispatched `sum` or `dot`, for any backend (`SimdView::dot` in
/// `view/ops.rs`, `SimdView::reduce` in `view/reduce/fold.rs`):
///
/// - one lane stream rounds `ROUNDINGS_PER_MULTIPLY_ADD` per block, over at
///   most `n / (UNROLL * lanes)` unrolled blocks plus `UNROLL - 1` blocks of
///   the remainder loop, and `lanes >= NARROWEST_LANES`;
/// - the four accumulators combine in `UNROLL - 1` additions;
/// - the horizontal reduction and the scalar-tail additions of `sum` each add
///   at most `lanes - 1`, with `lanes <= WIDEST_REGISTER_BYTES / size_of::<T>()`;
/// - the tail of `dot` joins the result in one addition.
fn kernel_rounding_depth<T: Real>(n: usize) -> usize {
    let blocks = n / (T::UNROLL * T::NARROWEST_LANES) + (T::UNROLL - 1);
    let widest_lanes = WIDEST_REGISTER_BYTES / size_of::<T>();
    ROUNDINGS_PER_MULTIPLY_ADD * blocks + (T::UNROLL - 1) + 2 * (widest_lanes - 1) + 1
}

/// Largest admissible `|kernel - exact|` plus `|reference - exact|` for `n`
/// terms with majorant `sum |x_i y_i|`: the kernel rounds in `T` along
/// `kernel_rounding_depth`, the `f64` reference sums left to right in `n`.
fn forward_error_tolerance<T: Real>(n: usize, majorant: f64) -> f64 {
    let kernel = gamma(kernel_rounding_depth::<T>(n), T::rounding_bound());
    let reference = gamma(n, f64::EPSILON);
    (kernel + reference) * majorant
}

/// Whether `actual` is within the forward-error tolerance of `reference`.
fn within_forward_error<T: Real>(actual: T, reference: f64, n: usize, majorant: f64) -> bool {
    (actual.widen() - reference).abs() <= forward_error_tolerance::<T>(n, majorant)
}

/// Left-to-right `f64` sum of the widened products and their majorant.
fn wide_dot<T: Real>(a: &[T], b: &[T]) -> (f64, f64) {
    a.iter()
        .zip(b)
        .fold((0.0, 0.0), |(total, majorant), (&x, &y)| {
            let product = x.widen() * y.widen();
            (total + product, majorant + product.abs())
        })
}

/// Left-to-right `f64` sum of the widened elements and their majorant.
fn wide_sum<T: Real>(data: &[T]) -> (f64, f64) {
    data.iter().fold((0.0, 0.0), |(total, majorant), &x| {
        (total + x.widen(), majorant + x.widen().abs())
    })
}

/// The check the properties replaced: absolute or relative tolerance `1e-2`.
fn legacy_approx_eq(x: f64, y: f64) -> bool {
    let abs_diff = (x - y).abs();
    abs_diff < 1e-2 || abs_diff / x.abs().max(y.abs()) < 1e-2
}

/// `2^k` by repeated doubling, exact while `k` stays below the exponent range.
fn pow2<T: Real>(k: u32) -> T {
    (0..k).fold(T::from_small(1), |value, _| T::from_small(2) * value)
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
fn ones_reduce_exactly<T: Real>() {
    let ones = vec![T::from_small(1); 1003];
    assert_eq!(dot::<T>(&ones, &ones).unwrap(), T::from_small(1003));
    assert_eq!(sum::<T>(&ones), T::from_small(1003));
}

/// Terms `+2^p, +1, -2^p, +1` repeated: the exact dot is `2` per quartet. Summed
/// left to right in `T`, `2^p + 1` rounds to `2^p` (ties to even), so the unit
/// carried into each `+2^p` is lost and the sequential result is `1` where the
/// exact one is `32`.
fn cancellation_fixture<T: Real>() -> (Vec<T>, Vec<T>) {
    let (high, low) = (
        pow2::<T>(T::DIGITS - T::DIGITS / 2),
        pow2::<T>(T::DIGITS / 2),
    );
    let one = T::from_small(1);
    let quartet = [
        (high, low),
        (one, one),
        (T::from_small(-1) * high, low),
        (one, one),
    ];
    quartet.iter().cycle().take(64).copied().unzip()
}

#[expect(
    clippy::float_cmp,
    reason = "the sequential sum is a small integer, exact in f64 and in T"
)]
fn legacy_check_rejects_a_correct_result_that_the_forward_error_bound_accepts<T: Real>() {
    let (a, b) = cancellation_fixture::<T>();
    let (_, majorant) = wide_dot(&a, &b);
    let exact = 32.0;
    let sequential = a
        .iter()
        .zip(&b)
        .fold(T::from_small(0), |total, (&x, &y)| total + x * y);
    assert_eq!(
        sequential.widen(),
        1.0,
        "ties-to-even drops the unit after `2^p`"
    );
    // An exactly rounded kernel returns `32`; the legacy check against the
    // sequential reference rejects it, the forward-error bound does not.
    assert!(!legacy_approx_eq(exact, sequential.widen()));
    assert!(within_forward_error(sequential, exact, a.len(), majorant));
    assert!(within_forward_error(
        dot::<T>(&a, &b).unwrap(),
        exact,
        a.len(),
        majorant
    ));
}

/// A tail of three elements with the wrong sign moves `1003` to `997`, a
/// relative change of `0.6%` that the legacy check accepts; the bound `~1e-2`
/// absolute on this majorant rejects it.
fn forward_error_bound_rejects_a_flipped_tail_that_the_legacy_check_accepts<T: Real>() {
    let (exact, majorant) = (1003.0, 1003.0);
    let flipped = T::from_small(997);
    assert!(legacy_approx_eq(flipped.widen(), exact));
    assert!(!within_forward_error(flipped, exact, 1003, majorant));
    assert!(within_forward_error(
        T::from_small(1003),
        exact,
        1003,
        majorant
    ));
}

#[test]
fn test_reduction_oracles_hold_for_every_shipped_float() {
    ones_reduce_exactly::<f32>();
    ones_reduce_exactly::<f64>();
    legacy_check_rejects_a_correct_result_that_the_forward_error_bound_accepts::<f32>();
    legacy_check_rejects_a_correct_result_that_the_forward_error_bound_accepts::<f64>();
    forward_error_bound_rejects_a_flipped_tail_that_the_legacy_check_accepts::<f32>();
    forward_error_bound_rejects_a_flipped_tail_that_the_legacy_check_accepts::<f64>();
}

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
