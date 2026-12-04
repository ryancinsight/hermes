use super::SimdOps;
use hermes_simd_core::sparse::{
    BlockedCooData, CsrData, DenseWithMaskData, SellPData, ValidatedData,
};

/// Computes sparse `SpMV` using CSR: `y += A · x`.
///
/// # Panics
/// Panics if `x.len() < ncols` or `y.len() < nrows`, or, for a primitive
/// integer `T`, on integer overflow under overflow checks in the sites of
/// [`spmv_scaled_csr`] other than the scaling. Structural CSR validation is
/// performed by [`ValidatedData::new`] before this function can be called.
#[inline(always)]
pub fn spmv_csr<T: SimdOps>(data: ValidatedData<CsrData<'_, T>>, x: &[T], y: &mut [T]) {
    T::spmv_csr(data, x, y);
}

/// Computes fused scaled sparse `SpMV` using CSR: `y += alpha * A · x`.
///
/// One row pass scales the row dot product by `alpha` before the single
/// `y[r]` write, instead of replaying the row for a separate `axpy`. The
/// zero-`alpha`, special-value, floating-point error and overflow contracts
/// are documented on [`SparseScaledSpMv::spmv_scaled`](crate::SparseScaledSpMv::spmv_scaled).
///
/// # Panics
/// Panics if `x.len() < ncols` or `y.len() < nrows` (also for a zero `alpha`),
/// or, for a primitive integer `T`, on integer overflow under overflow checks
/// in the accumulator combine, the horizontal reduction, the scalar tail, the
/// scaling or the `y` update. The lane multiply-add wraps (see `# Overflow` of
/// [`SparseScaledSpMv::spmv_scaled`](crate::SparseScaledSpMv::spmv_scaled)).
///
/// # Examples
///
/// ```
/// use hermes_simd::{spmv_scaled_csr, CsrData, ValidatedData};
///
/// let csr = CsrData::new(&[2.0f32][..], &[0][..], &[0, 1, 1][..], 2, 1);
/// let data = ValidatedData::new(csr).expect("invariant: the fixture is valid CSR");
/// let mut y = [4.0, 5.0];
/// spmv_scaled_csr(data, 0.5, &[3.0], &mut y);
/// assert_eq!(y, [7.0, 5.0]);
/// ```
#[inline(always)]
pub fn spmv_scaled_csr<T: SimdOps>(
    data: ValidatedData<CsrData<'_, T>>,
    alpha: T,
    x: &[T],
    y: &mut [T],
) {
    T::spmv_scaled_csr(data, alpha, x, y);
}

/// Computes sparse `SpMV` using const-generic Blocked-COO tiles.
///
/// # Panics
/// Panics if `x.len() < ncols` or `y.len() < nrows`. Structural Blocked-COO
/// validation is performed by [`ValidatedData::new`] before this function can be
/// called. Under overflow checks, primitive integer products, combines,
/// reductions and destination additions can panic. See [`crate::SparseSpMv::spmv`].
#[inline(always)]
pub fn spmv_bcoo<T: SimdOps, const BM: usize, const BN: usize>(
    data: ValidatedData<BlockedCooData<'_, T, BM, BN>>,
    x: &[T],
    y: &mut [T],
) {
    T::spmv_bcoo::<BM, BN>(data, x, y);
}

/// Computes sparse `SpMV` using Dense-with-Mask.
///
/// # Panics
/// Panics if `x.len() < ncols`, `y.len() < nrows`, the matrix dimensions
/// overflow, or the value and packed-mask lengths do not exactly match
/// `nrows * ncols`. Under overflow checks, primitive integer scalar products,
/// scalar sums, vector combines, reductions and destination additions can
/// panic. See [`crate::SparseSpMv::spmv`].
#[inline(always)]
pub fn spmv_dense_masked<T: SimdOps>(data: DenseWithMaskData<'_, T>, x: &[T], y: &mut [T]) {
    T::spmv_dense_masked(data, x, y);
}

/// Computes sparse `SpMV` using const-generic Sliced ELLPACK (SELL-p).
/// Writes only the first `nrows` entries of `y`. A vectorized slice includes
/// its stored padding lanes in the arithmetic.
///
/// # Panics
/// Panics if `x.len() < ncols` or `y.len() < nrows`. Structural SELL-p
/// validation is performed by [`ValidatedData::new`] before this function can be
/// called. Under overflow checks, primitive integer scalar products and sums,
/// vector combines and destination additions can panic after earlier rows
/// have been written. See [`crate::SparseSpMv::spmv`].
#[inline(always)]
pub fn spmv_sellp<T: SimdOps, const C: usize>(
    data: ValidatedData<SellPData<'_, T, C>>,
    x: &[T],
    y: &mut [T],
) {
    T::spmv_sellp::<C>(data, x, y);
}
