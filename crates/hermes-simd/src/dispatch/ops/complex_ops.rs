use super::{SimdError, SimdOps};
use crate::dispatch::complex;
use hermes_simd_core::scalar::Scalar as ScalarTrait;

/// Multiplies interleaved complex values in-place using a monomorphized SIMD architecture.
///
/// Inputs are primitive lane slices in `[re0, im0, re1, im1, ...]` order. `a`
/// is updated with `a[i] * b[i]`; when `CONJ_B` is true, the operation is
/// `a[i] * conj(b[i])`.
///
/// # Errors
///
/// Returns [`SimdError::LengthMismatch`] when the slices have different
/// lengths or their common length is odd.
#[inline]
pub fn interleaved_complex_mul_assign<T, A, const CONJ_B: bool>(
    a: &mut [T],
    b: &[T],
) -> Result<(), SimdError>
where
    T: ScalarTrait + core::ops::Neg<Output = T>,
    A: hermes_simd_core::arch::SimdArch
        + hermes_simd_core::kernel::SimdArith<T>
        + hermes_simd_core::kernel::SimdLoadStore<T>
        + hermes_simd_core::kernel::SimdPermute<T>,
{
    complex::interleaved_complex_mul_assign::<T, A, CONJ_B>(a, b)
}

/// Computes an interleaved complex dot product using a monomorphized SIMD architecture.
///
/// Inputs are primitive lane slices in `[re0, im0, re1, im1, ...]` order. The
/// result is `(re, im)` for `sum(a[i] * b[i])`; when `CONJ_B` is true, the
/// operation is `sum(a[i] * conj(b[i]))`.
///
/// # Errors
///
/// Returns [`SimdError::LengthMismatch`] when the slices have different
/// lengths or their common length is odd.
#[inline]
pub fn interleaved_complex_dot<T, A, const CONJ_B: bool>(
    a: &[T],
    b: &[T],
) -> Result<(T, T), SimdError>
where
    T: ScalarTrait + core::ops::Neg<Output = T>,
    A: hermes_simd_core::arch::SimdArch
        + hermes_simd_core::kernel::SimdArith<T>
        + hermes_simd_core::kernel::SimdLoadStore<T>
        + hermes_simd_core::kernel::SimdPermute<T>,
{
    complex::interleaved_complex_dot::<T, A, CONJ_B>(a, b)
}

/// Multiplies interleaved complex values in-place using Hermes runtime provider selection.
///
/// # Errors
///
/// Returns [`SimdError::LengthMismatch`] when the slices have different
/// lengths or their common length is odd.
#[inline]
pub fn interleaved_complex_mul_assign_runtime<T, const CONJ_B: bool>(
    a: &mut [T],
    b: &[T],
) -> Result<(), SimdError>
where
    T: SimdOps + core::ops::Neg<Output = T>,
{
    T::interleaved_complex_mul_assign::<CONJ_B>(a, b)
}

/// Computes an interleaved complex dot product using Hermes runtime provider selection.
///
/// # Errors
///
/// Returns [`SimdError::LengthMismatch`] when the slices have different
/// lengths or their common length is odd.
#[inline]
pub fn interleaved_complex_dot_runtime<T, const CONJ_B: bool>(
    a: &[T],
    b: &[T],
) -> Result<(T, T), SimdError>
where
    T: SimdOps + core::ops::Neg<Output = T>,
{
    T::interleaved_complex_dot::<CONJ_B>(a, b)
}

/// Computes a real-by-interleaved-complex dot product using a monomorphized
/// SIMD architecture.
///
/// # Errors
///
/// Returns [`SimdError::LengthMismatch`] unless `weights.len()` is exactly
/// twice `real.len()`, or [`SimdError::UnsupportedTarget`] when architecture
/// `A` is not available on the current processor.
#[inline]
pub fn real_interleaved_complex_dot<T, A>(real: &[T], weights: &[T]) -> Result<(T, T), SimdError>
where
    T: ScalarTrait,
    A: hermes_simd_core::arch::SimdArch
        + hermes_simd_core::kernel::SimdArith<T>
        + hermes_simd_core::kernel::SimdLoadStore<T>
        + hermes_simd_core::kernel::SimdPermute<T>,
{
    complex::real_interleaved_complex_dot::<T, A>(real, weights)
}

/// Computes a real-by-interleaved-complex dot product using Hermes runtime
/// provider selection.
///
/// # Errors
///
/// Returns [`SimdError::LengthMismatch`] unless `weights.len()` is exactly
/// twice `real.len()`.
#[inline]
pub fn real_interleaved_complex_dot_runtime<T>(
    real: &[T],
    weights: &[T],
) -> Result<(T, T), SimdError>
where
    T: SimdOps,
{
    T::real_interleaved_complex_dot(real, weights)
}
