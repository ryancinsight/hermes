//! Property and fixed-input oracles for the dispatched reductions.
//!
//! `sum` and `dot` reorder additions across lanes, so the kernels are
//! compared with an `f64` reference under a forward-error bound derived
//! from the reduction depth, never under a tolerance relative to the
//! result. The `F16` properties at the end of this file use the same
//! derived bound with binary16's unit roundoff, and elementwise `F16`
//! multiplication — one correctly rounded operation per element — is held
//! to bit equality, like its binary32/64 analogue.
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
//! while every product and partial sum is normal or zero. The strategies
//! sample values uniformly up to magnitude 1000, so a subnormal `f32` operand
//! has probability about `1e-41` per draw. The `F16` strategies sample up to
//! magnitude 10, so their products and partial sums stay far inside the
//! binary16 normal range except for draws of vanishing probability.

use eunomia::RealField;
#[cfg(target_arch = "aarch64")]
use hermes_simd::Neon;
use hermes_simd::{
    dot, elementwise_mul, sum, Scalar, SimdArch, SimdKernel, SimdOps, SimdView, Unaligned,
};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use hermes_simd::{Avx2, Avx512};
use hermes_simd_core::kernel::SimdStorage;
use hermes_simd_core::scalar::{FloatElement, NumericElement};
use proptest::prelude::*;

/// Roundings one multiply-add step can add to a term: a separate multiply and
/// add. A fused multiply-add rounds once, so this bounds both forms.
const ROUNDINGS_PER_MULTIPLY_ADD: usize = 2;

/// Extremal reduction constants over the backends dispatchable on the
/// compiling target, for one scalar type: the widest unroll factor, the
/// narrowest lane count and the widest lane count of the set.
/// `kernel_rounding_depth` reads its depth from these extrema, never from
/// one backend's constants by proxy.
trait BackendExtremes {
    /// `(max UNROLL_FACTOR, min LANE_COUNT, max LANE_COUNT)` over the
    /// backends dispatchable on the compiling target.
    fn extremes() -> (usize, usize, usize);
}

macro_rules! backend_extremes {
    ($t:ty) => {
        impl BackendExtremes for $t {
            fn extremes() -> (usize, usize, usize) {
                let mut unroll = <Scalar as SimdStorage<$t>>::UNROLL_FACTOR;
                let mut narrowest = <Scalar as SimdStorage<$t>>::LANE_COUNT;
                let mut widest = <Scalar as SimdStorage<$t>>::LANE_COUNT;
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                {
                    unroll = unroll
                        .max(<Avx2 as SimdStorage<$t>>::UNROLL_FACTOR)
                        .max(<Avx512 as SimdStorage<$t>>::UNROLL_FACTOR);
                    narrowest = narrowest
                        .min(<Avx2 as SimdStorage<$t>>::LANE_COUNT)
                        .min(<Avx512 as SimdStorage<$t>>::LANE_COUNT);
                    widest = widest
                        .max(<Avx2 as SimdStorage<$t>>::LANE_COUNT)
                        .max(<Avx512 as SimdStorage<$t>>::LANE_COUNT);
                }
                #[cfg(target_arch = "aarch64")]
                {
                    unroll = unroll.max(<Neon as SimdStorage<$t>>::UNROLL_FACTOR);
                    narrowest = narrowest.min(<Neon as SimdStorage<$t>>::LANE_COUNT);
                    widest = widest.max(<Neon as SimdStorage<$t>>::LANE_COUNT);
                }
                (unroll, narrowest, widest)
            }
        }

        // The relations the extremal construction is audited against:
        // Scalar is narrowest-or-tied, lane counts widen with the ISA, and
        // the unroll factor is uniform across the set. A backend added to
        // the dispatchable set must be added to `BackendExtremes` and to
        // these assertions in the same change; a backend whose constants
        // break the relations fails compilation here instead of silently
        // turning the depth below into an under-estimate.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        const _: () = {
            assert!(
                <Scalar as SimdStorage<$t>>::LANE_COUNT <= <Avx2 as SimdStorage<$t>>::LANE_COUNT
            );
            assert!(
                <Scalar as SimdStorage<$t>>::LANE_COUNT <= <Avx512 as SimdStorage<$t>>::LANE_COUNT
            );
            assert!(
                <Avx2 as SimdStorage<$t>>::LANE_COUNT <= <Avx512 as SimdStorage<$t>>::LANE_COUNT
            );
            assert!(
                <Scalar as SimdStorage<$t>>::UNROLL_FACTOR
                    == <Avx2 as SimdStorage<$t>>::UNROLL_FACTOR
            );
            assert!(
                <Scalar as SimdStorage<$t>>::UNROLL_FACTOR
                    == <Avx512 as SimdStorage<$t>>::UNROLL_FACTOR
            );
        };
        #[cfg(target_arch = "aarch64")]
        const _: () = {
            assert!(
                <Scalar as SimdStorage<$t>>::LANE_COUNT <= <Neon as SimdStorage<$t>>::LANE_COUNT
            );
            assert!(
                <Scalar as SimdStorage<$t>>::UNROLL_FACTOR
                    == <Neon as SimdStorage<$t>>::UNROLL_FACTOR
            );
        };
    };
}

backend_extremes!(f32);
backend_extremes!(f64);
backend_extremes!(eunomia::F16);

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
///   the remainder loop, with `UNROLL` the widest unroll factor and `lanes`
///   the narrowest lane count over the backends dispatchable on this target
///   (the combination that maximizes the block count);
/// - the accumulators combine in `UNROLL - 1` additions;
/// - the horizontal reduction adds at most `lanes - 1` roundings to a term,
///   in the main stream or in the masked tail vector, with `lanes` the
///   widest lane count over the same set; counting both is a conservative
///   upper bound;
/// - the tail joins the result in one addition.
///
/// The constants are the extremal values over the dispatchable set
/// (`BackendExtremes`), not one backend's constants read by proxy: the
/// production kernels take their depth from the *dispatched* backend
/// (`Arch::UNROLL_FACTOR` in `view/ops.rs` and `view/reduce/fold.rs`), so
/// an oracle built from a single backend's constants is an upper bound
/// only while that backend happens to be extremal. The const assertions
/// stamped beside the `BackendExtremes` impls pin the relations within the
/// set, so a backend whose constants fall outside them fails compilation
/// of this file instead of silently turning this depth into an
/// under-estimate.
fn kernel_rounding_depth<T>(n: usize) -> usize
where
    T: BackendExtremes,
{
    let (unroll, narrowest_lanes, widest_lanes) = T::extremes();
    let blocks = n / (unroll * narrowest_lanes) + (unroll - 1);
    ROUNDINGS_PER_MULTIPLY_ADD * blocks + (unroll - 1) + 2 * (widest_lanes - 1) + 1
}

/// Largest admissible `|kernel - exact|` plus `|reference - exact|` for `n`
/// terms with majorant `sum |x_i y_i|`: the kernel rounds in `T` along
/// `kernel_rounding_depth` with unit roundoff bounded by `T::EPSILON` (twice
/// the round-to-nearest unit roundoff), the `f64` reference sums left to right
/// in `n`.
fn forward_error_tolerance<T>(n: usize, majorant: f64) -> f64
where
    T: RealField + BackendExtremes,
{
    let kernel = gamma(kernel_rounding_depth::<T>(n), T::EPSILON.to_f64());
    let reference = gamma(n, f64::EPSILON);
    (kernel + reference) * majorant
}

/// Whether `actual` is within the forward-error tolerance of `reference`.
fn within_forward_error<T>(actual: T, reference: f64, n: usize, majorant: f64) -> bool
where
    T: RealField + BackendExtremes,
{
    (actual.to_f64() - reference).abs() <= forward_error_tolerance::<T>(n, majorant)
}

/// The `F16` forward-error tolerance: the same derivation as
/// `forward_error_tolerance`, with binary16's unit-roundoff bound in place
/// of the `RealField` epsilon the binary32/64 path reads from the trait
/// (`eunomia::F16` implements no `RealField`). `F16::EPSILON` is twice the
/// round-to-nearest unit roundoff, the same convention as the generic path.
fn f16_forward_error_tolerance(n: usize, majorant: f64) -> f64 {
    let kernel = gamma(
        kernel_rounding_depth::<eunomia::F16>(n),
        f64::from(eunomia::F16::EPSILON.to_f32()),
    );
    let reference = gamma(n, f64::EPSILON);
    (kernel + reference) * majorant
}

/// Whether an `F16` kernel result is within the forward-error tolerance of
/// the `f64` reference, mirroring `within_forward_error`.
fn within_f16_forward_error(actual: eunomia::F16, reference: f64, n: usize, majorant: f64) -> bool {
    (actual.to_f64() - reference).abs() <= f16_forward_error_tolerance(n, majorant)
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

/// Whether one explicit backend's `sum` and `dot` over `a`/`b` lie within
/// the forward-error bound. A backend the host cannot execute constructs
/// no view and is vacuously true here; which backends a given host
/// executed is reported — and in CI asserted — by
/// `backend_coverage_tests.rs`, not by this oracle.
fn backend_reductions_within_forward_error<T, A>(a: &[T], b: &[T]) -> bool
where
    T: SimdOps + RealField + BackendExtremes,
    A: SimdArch + SimdKernel<T>,
{
    let Some(view_a) = SimdView::<T, A, Unaligned>::new(a) else {
        return true;
    };
    let Some(view_b) = SimdView::<T, A, Unaligned>::new(b) else {
        return true;
    };
    let (sum_reference, sum_majorant) = wide_sum(a);
    if !within_forward_error(view_a.sum(), sum_reference, a.len(), sum_majorant) {
        return false;
    }
    let (dot_reference, dot_majorant) = wide_dot(a, b);
    match view_a.dot(&view_b) {
        Ok(actual) => within_forward_error(actual, dot_reference, a.len(), dot_majorant),
        Err(_) => false,
    }
}

macro_rules! backend_reduction_properties {
    ($module:ident, $t:ty) => {
        mod $module {
            use super::*;

            /// Non-dyadic operands: `m / 7` has a repeating binary
            /// expansion, so partial sums genuinely round and different
            /// evaluation orders genuinely diverge — the data the
            /// exactly-representable fixtures in `host_capability_tests.rs`
            /// cannot supply.
            fn operand_pairs() -> impl Strategy<Value = (Vec<$t>, Vec<$t>)> {
                fn scaled(values: Vec<i32>) -> Vec<$t> {
                    values.iter().map(|&m| (m as $t) / 7.0).collect()
                }
                prop::collection::vec(-7000i32..7000, 0..500)
                    .prop_map(|v| scaled(v))
                    .prop_flat_map(|a| {
                        let len = a.len();
                        (
                            Just(a),
                            prop::collection::vec(-7000i32..7000, len).prop_map(|v| scaled(v)),
                        )
                    })
            }

            proptest! {
                /// Every dispatchable backend's reduction partition is
                /// bound-checked on the same non-dyadic data, not only the
                /// one backend runtime dispatch happens to select on this
                /// host: `sum` and `dot` reassociate per backend, so the
                /// dispatched-path properties above leave every other
                /// backend's partition unchecked.
                #[test]
                fn prop_sum_and_dot_within_forward_error_on_every_backend((a, b) in operand_pairs()) {
                    prop_assert!(
                        backend_reductions_within_forward_error::<$t, Scalar>(&a, &b),
                        "Scalar backend out of bound for n = {}",
                        a.len(),
                    );
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    {
                        prop_assert!(
                            backend_reductions_within_forward_error::<$t, Avx2>(&a, &b),
                            "Avx2 backend out of bound for n = {}",
                            a.len(),
                        );
                        prop_assert!(
                            backend_reductions_within_forward_error::<$t, Avx512>(&a, &b),
                            "Avx512 backend out of bound for n = {}",
                            a.len(),
                        );
                    }
                    #[cfg(target_arch = "aarch64")]
                    prop_assert!(
                        backend_reductions_within_forward_error::<$t, Neon>(&a, &b),
                        "Neon backend out of bound for n = {}",
                        a.len(),
                    );
                }
            }
        }
    };
}

backend_reduction_properties!(binary32_backends, f32);
backend_reduction_properties!(binary64_backends, f64);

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
    T: SimdOps + RealField + BackendExtremes,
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

/// Flipping the sign of three of the `1003` unit terms moves the result by
/// `6`, outside the bound on this majorant for either format (about `2e-2`
/// for `f32`); the exact count is inside it.
fn forward_error_tolerance_rejects_a_flipped_tail<T>()
where
    T: SimdOps + RealField + BackendExtremes,
{
    let n = 1003;
    let exact = f64::from_count(n);
    assert!(!within_forward_error(T::from_count(n - 6), exact, n, exact));
    assert!(within_forward_error(T::from_count(n), exact, n, exact));
}

#[test]
fn test_reduction_fixtures_satisfy_the_forward_error_oracle() {
    ones_reduce_exactly::<f32>();
    ones_reduce_exactly::<f64>();
    cancellation_fixture_stays_within_forward_error::<f32>();
    cancellation_fixture_stays_within_forward_error::<f64>();
    forward_error_tolerance_rejects_a_flipped_tail::<f32>();
    forward_error_tolerance_rejects_a_flipped_tail::<f64>();
}

proptest! {
    /// The `F16` sum is compared with the widened `f64` reference under the
    /// derived forward-error bound, the same oracle as the binary32/64
    /// properties — not against a sequential binary16 fold under a fixed
    /// tolerance.
    #[test]
    fn prop_sum_f16(ref_data in prop::collection::vec(-10.0f32..10.0f32, 0..100)) {
        let f16_data: Vec<eunomia::F16> = ref_data.iter().map(|&x| eunomia::F16::from_f32(x)).collect();
        let actual = sum::<eunomia::F16>(&f16_data);
        let (reference, majorant) = wide_sum(&f16_data);
        prop_assert!(
            within_f16_forward_error(actual, reference, f16_data.len(), majorant),
            "f16 sum {actual:?} against {reference} for n = {}, majorant {majorant}",
            f16_data.len(),
        );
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
        let (reference, majorant) = wide_dot(&f16_a, &f16_b);
        prop_assert!(
            within_f16_forward_error(actual, reference, f16_a.len(), majorant),
            "f16 dot {actual:?} against {reference} for n = {}, majorant {majorant}",
            f16_a.len(),
        );
    }

    /// One correctly rounded multiplication per element on both sides, so
    /// the results are equal bit for bit and no tolerance applies — the
    /// same standard as `prop_elementwise_mul_equals_the_rounded_product`
    /// for binary32/64.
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
            prop_assert_eq!(
                actual[i].to_bits(),
                expected[i].to_bits(),
                "f16 mul mismatch at {}: actual = {:?}, expected = {:?}",
                i,
                actual[i],
                expected[i],
            );
        }
    }
}
