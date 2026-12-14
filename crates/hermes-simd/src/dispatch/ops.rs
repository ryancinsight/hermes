use super::simd_ops::SimdOps;
use hermes_simd_core::view::SimdError;

mod complex_ops;
mod matrix;
mod sparse;

pub use complex_ops::*;
pub use matrix::*;
pub use sparse::*;

/// Computes the sum of elements in the slice using runtime-dispatched SIMD.
#[inline(always)]
pub fn sum<T: SimdOps>(data: &[T]) -> T {
    T::sum(data)
}

/// Computes the minimum element of the slice using runtime-dispatched SIMD.
///
/// Returns `T::MAX_VALUE` for empty slices.
///
/// NaN is ignored, wherever it sits: the result is the minimum of the
/// non-NaN elements, and a slice of only NaN reduces to the same identity an
/// empty slice does (`+inf` for floats). This is `fmin` semantics, the same
/// as [`f64::min`], and it holds identically on the scalar tail and every
/// vector backend, so a caller gets one answer for one input regardless of
/// length or dispatch.
#[inline(always)]
pub fn min<T: SimdOps>(data: &[T]) -> T {
    T::min(data)
}

/// Computes the maximum element of the slice using runtime-dispatched SIMD.
///
/// Returns `T::MIN_VALUE` for empty slices.
///
/// NaN is ignored, wherever it sits, as for [`min`]: `fmax` semantics, and an
/// all-NaN slice reduces to the empty-slice identity (`-inf` for floats).
#[inline(always)]
pub fn max<T: SimdOps>(data: &[T]) -> T {
    T::max(data)
}

/// Reduces the slice to `Σ |x|` (L1-norm accumulator); `T::ZERO` for empty.
///
/// Signed integer `|MIN|` saturates to `MAX`, following Eunomia's `abs`.
#[inline(always)]
pub fn abs_sum<T: SimdOps>(data: &[T]) -> T {
    T::abs_sum(data)
}

/// Reduces the slice to `max |x|` (∞-norm accumulator); `T::ZERO` for empty.
///
/// Signed integer `|MIN|` saturates to `MAX`, following Eunomia's `abs`.
#[inline(always)]
pub fn abs_max<T: SimdOps>(data: &[T]) -> T {
    T::abs_max(data)
}

/// Multiplies every element of `data` by `scalar` in-place.
#[inline(always)]
pub fn scale<T: SimdOps>(data: &mut [T], scalar: T) {
    T::scale(data, scalar);
}

/// Returns the first minimum, or `None` for empty or NaN-containing data.
#[inline(always)]
pub fn argmin<T: SimdOps>(data: &[T]) -> Option<(usize, T)> {
    T::argmin(data)
}

/// Returns the first maximum, or `None` for empty or NaN-containing data.
#[inline(always)]
pub fn argmax<T: SimdOps>(data: &[T]) -> Option<(usize, T)> {
    T::argmax(data)
}

/// Computes the dot product of two slices using runtime-dispatched SIMD.
///
/// # Errors
///
/// Returns [`SimdError::LengthMismatch`] when the slices have different
/// lengths.
#[inline(always)]
pub fn dot<T: SimdOps>(a: &[T], b: &[T]) -> Result<T, SimdError> {
    T::dot(a, b)
}

/// Fused row update `out[i] += alpha * x[i]` (AXPY) via runtime-dispatched
/// SIMD with no temporary allocation. Errors on length mismatch.
///
/// # Errors
///
/// Returns [`SimdError::LengthMismatch`] when `x` and `out` have different
/// lengths.
#[inline(always)]
pub fn axpy<T: SimdOps>(alpha: T, x: &[T], out: &mut [T]) -> Result<(), SimdError> {
    T::axpy(alpha, x, out)
}

/// Fused ternary update `out[i] += alpha * a[i] * b[i]` without a temporary.
///
/// # Errors
/// Returns [`SimdError::LengthMismatch`] when `a`, `b`, and `out` do not have
/// equal lengths.
#[inline(always)]
pub fn axpy_mul<T: SimdOps>(alpha: T, a: &[T], b: &[T], out: &mut [T]) -> Result<(), SimdError> {
    T::axpy_mul(alpha, a, b, out)
}

/// Fused dual-output update `out_a[i] += alpha_a * x_a[i]` and
/// `out_b[i] += alpha_b * x_b[i]` in one runtime-dispatched SIMD pass with
/// no temporary allocation. Bit-identical to two separate [`axpy`] calls.
///
/// # Errors
/// Returns [`SimdError::LengthMismatch`] when the four slices do not have
/// equal lengths.
#[inline(always)]
pub fn axpy_pair<T: SimdOps>(
    alpha_a: T,
    x_a: &[T],
    out_a: &mut [T],
    alpha_b: T,
    x_b: &[T],
    out_b: &mut [T],
) -> Result<(), SimdError> {
    T::axpy_pair(alpha_a, x_a, out_a, alpha_b, x_b, out_b)
}

/// Fused multi-row update `out[row, i] += alphas[row] * x[i]` via one
/// runtime-dispatched SIMD kernel. `out` is a row-major strided window.
///
/// # Errors
///
/// Returns [`SimdError::LengthMismatch`] when `alphas` or `x` is shorter than
/// the requested shape, `row_stride < cols`, or `out` does not cover the
/// requested rows and columns.
#[inline(always)]
pub fn axpy_rows<T: SimdOps>(
    alphas: &[T],
    x: &[T],
    out: &mut [T],
    row_stride: usize,
    rows: usize,
    cols: usize,
) -> Result<(), SimdError> {
    T::axpy_rows(alphas, x, out, row_stride, rows, cols)
}

/// Fused batched multi-row update:
/// `out[row, i] += sum_k alphas[k, row] * x_panel[k, i]` via one
/// runtime-dispatched SIMD kernel. `alphas` is depth-major with `rows`
/// elements per depth, `x_panel` is depth-major with `cols` elements per
/// depth, and `out` is a row-major strided window.
///
/// # Errors
///
/// Returns [`SimdError::LengthMismatch`] when either input panel is shorter
/// than the requested shape, `row_stride < cols`, or `out` does not cover the
/// requested rows and columns.
#[inline(always)]
pub fn axpy_rows_batch<T: SimdOps>(
    alphas: &[T],
    x_panel: &[T],
    out: &mut [T],
    row_stride: usize,
    rows: usize,
    depth: usize,
    cols: usize,
) -> Result<(), SimdError> {
    T::axpy_rows_batch(alphas, x_panel, out, row_stride, rows, depth, cols)
}

/// Computes the elementwise multiplication of two slices and writes to `out`.
///
/// # Errors
///
/// Returns [`SimdError::LengthMismatch`] when the input and output lengths do
/// not match.
#[inline(always)]
pub fn elementwise_mul<T: SimdOps>(a: &[T], b: &[T], out: &mut [T]) -> Result<(), SimdError> {
    T::elementwise_mul(a, b, out)
}

/// Computes the elementwise sum of two slices and writes to `out`.
///
/// # Errors
///
/// Returns [`SimdError::LengthMismatch`] when the input and output lengths do
/// not match.
#[inline(always)]
pub fn elementwise_add<T: SimdOps>(a: &[T], b: &[T], out: &mut [T]) -> Result<(), SimdError> {
    T::elementwise_add(a, b, out)
}

/// Computes the elementwise difference of two slices and writes to `out`.
///
/// # Errors
///
/// Returns [`SimdError::LengthMismatch`] when the input and output lengths do
/// not match.
#[inline(always)]
pub fn elementwise_sub<T: SimdOps>(a: &[T], b: &[T], out: &mut [T]) -> Result<(), SimdError> {
    T::elementwise_sub(a, b, out)
}

/// Computes the elementwise quotient of two slices and writes to `out`.
///
/// Integer lanes follow the element type's `/`: for Eunomia's `I8`, `I16`
/// and `I32` wrappers `MIN / -1` wraps to `MIN`; for the primitive integers it
/// panics, as `i32::MIN / -1` does.
///
/// # Errors
///
/// Returns [`SimdError::LengthMismatch`] when the input and output lengths do
/// not match.
///
/// # Panics
///
/// Panics when an integer divisor in `b` is zero, for the primitive integers
/// and Eunomia's `I8`, `I16` and `I32` alike, and when a primitive integer
/// lane computes `MIN / -1`. The padding lanes of a partial SIMD tail never
/// divide.
#[inline(always)]
pub fn elementwise_div<T: SimdOps>(a: &[T], b: &[T], out: &mut [T]) -> Result<(), SimdError> {
    T::elementwise_div(a, b, out)
}

pub use super::modular::ntt_butterfly_stage_u64;

/// Computes the sum of elements matching a boolean mask.
#[inline(always)]
pub fn masked_sum<T: SimdOps>(data: &[T], mask: &[bool]) -> T {
    T::masked_sum(data, mask)
}

/// Computes the dot product of elements matching a boolean mask.
///
/// # Errors
///
/// Returns [`SimdError::LengthMismatch`] when `a`, `b`, and `mask` do not have
/// equal lengths.
#[inline(always)]
pub fn masked_dot<T: SimdOps>(a: &[T], b: &[T], mask: &[bool]) -> Result<T, SimdError> {
    T::masked_dot(a, b, mask)
}

/// Computes the elementwise sum of elements matching a boolean mask.
///
/// # Errors
///
/// Returns [`SimdError::LengthMismatch`] when `a`, `b`, `mask`, and `out` do
/// not have equal lengths.
#[inline(always)]
pub fn masked_add<T: SimdOps>(
    a: &[T],
    b: &[T],
    mask: &[bool],
    out: &mut [T],
) -> Result<(), SimdError> {
    T::masked_add(a, b, mask, out)
}

/// Computes the horizontal sum of population counts of all elements using runtime-dispatched SIMD.
#[inline(always)]
pub fn reduce_popcount<T: SimdOps>(data: &[T]) -> usize {
    T::reduce_popcount(data)
}

/// Computes the horizontal sum of population counts of `a[i] & b[i]` using runtime-dispatched SIMD.
///
/// # Errors
///
/// Returns [`SimdError::LengthMismatch`] when the slices have different
/// lengths.
#[inline(always)]
pub fn reduce_popcount_and<T: SimdOps>(a: &[T], b: &[T]) -> Result<usize, SimdError> {
    T::reduce_popcount_and(a, b)
}

/// Computes the horizontal sum of population counts of `a[i] | b[i]` using runtime-dispatched SIMD.
///
/// # Errors
///
/// Returns [`SimdError::LengthMismatch`] when the slices have different
/// lengths.
#[inline(always)]
pub fn reduce_popcount_or<T: SimdOps>(a: &[T], b: &[T]) -> Result<usize, SimdError> {
    T::reduce_popcount_or(a, b)
}

/// Computes the horizontal sum of population counts of `a[i] ^ b[i]` (Hamming distance) using runtime-dispatched SIMD.
///
/// # Errors
///
/// Returns [`SimdError::LengthMismatch`] when the slices have different
/// lengths.
#[inline(always)]
pub fn reduce_popcount_xor<T: SimdOps>(a: &[T], b: &[T]) -> Result<usize, SimdError> {
    T::reduce_popcount_xor(a, b)
}
