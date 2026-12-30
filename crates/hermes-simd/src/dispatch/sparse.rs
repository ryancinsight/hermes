//! Runtime-dispatched sparse matrix-vector and segment products.

use hermes_simd_core::arch::SimdArch;
use hermes_simd_core::kernel::{SimdArith, SimdGather, SimdLoadStore, SimdMask, SimdReduce};
use hermes_simd_core::scalar::Scalar;
use hermes_simd_core::sparse::{
    BlockedCoo, BlockedCooData, Csr, CsrData, DenseWithMask, DenseWithMaskData, SellP, SellPData,
    SparseScaledSpMv, SparseSpMv, SparseView, Validated, ValidatedData,
};
use hermes_simd_macros::runtime_dispatch;

#[runtime_dispatch(avx512f, avx2, neon, scalar)]
pub(super) fn dispatch_spmv_csr_kernel<T, A>(
    data: ValidatedData<CsrData<'_, T>>,
    x: &[T],
    y: &mut [T],
) where
    T: Scalar,
    A: SimdArch + SimdLoadStore<T> + SimdArith<T> + SimdGather<T> + SimdReduce<T>,
{
    SparseView::<T, Validated<Csr>, A>::from_validated_csr(data).spmv(x, y);
}

#[runtime_dispatch(avx512f, avx2, neon, scalar)]
pub(super) fn dispatch_spmv_scaled_csr_kernel<T, A>(
    data: ValidatedData<CsrData<'_, T>>,
    alpha: T,
    x: &[T],
    y: &mut [T],
) where
    T: Scalar,
    A: SimdArch + SimdLoadStore<T> + SimdArith<T> + SimdGather<T> + SimdReduce<T>,
{
    SparseView::<T, Validated<Csr>, A>::from_validated_csr(data).spmv_scaled(alpha, x, y);
}

#[runtime_dispatch(avx512f, avx2, neon, scalar)]
pub(super) fn dispatch_spmv_dense_masked_kernel<T, A>(
    data: DenseWithMaskData<'_, T>,
    x: &[T],
    y: &mut [T],
) where
    T: Scalar,
    A: SimdArch + SimdLoadStore<T> + SimdArith<T> + SimdMask<T> + SimdReduce<T>,
{
    SparseView::<T, DenseWithMask, A>::from_dense_with_mask(data).spmv(x, y);
}

#[runtime_dispatch(avx512f, avx2, neon, scalar)]
pub(super) fn dispatch_spmv_sellp_kernel<T, const C: usize, A>(
    data: ValidatedData<SellPData<'_, T, C>>,
    x: &[T],
    y: &mut [T],
) where
    T: Scalar,
    A: SimdArch + SimdLoadStore<T> + SimdArith<T> + SimdGather<T>,
{
    SparseView::<T, Validated<SellP<C>>, A>::from_validated_sellp(data).spmv(x, y);
}

#[runtime_dispatch(avx512f, avx2, neon, scalar)]
pub(super) fn dispatch_spmv_bcoo_kernel<T, const BM: usize, const BN: usize, A>(
    data: ValidatedData<BlockedCooData<'_, T, BM, BN>>,
    x: &[T],
    y: &mut [T],
) where
    T: Scalar,
    A: SimdArch + SimdLoadStore<T> + SimdArith<T> + SimdReduce<T>,
{
    SparseView::<T, Validated<BlockedCoo<BM, BN>>, A>::from_validated_blocked_coo(data).spmv(x, y);
}

/// Ordered products of gathered contiguous lane slices, for binary32 and binary64.
pub trait SegmentProduct: Copy {
    /// For each lane add the left fold of `c` times the operand lanes, without
    /// contraction or horizontal reduction. Separate calls accumulate in call order.
    /// The bit contract assumes ordinary IEEE rounding and finite intermediates.
    /// A zero-operand path adds the constant. Arity four and up uses scalar order.
    ///
    /// # Errors
    /// Unequal lengths fail before the first write.
    fn segment_add<const N: usize>(
        c: Self,
        rows: [&[Self]; N],
        dst: &mut [Self],
    ) -> Result<(), hermes_simd_core::view::SimdError>;
}

#[runtime_dispatch(avx512f, avx2, neon, scalar)]
fn dispatch_segment_kernel<T, const N: usize, A>(
    c: T,
    rows: [&[T]; N],
    dst: &mut [T],
) -> Result<(), hermes_simd_core::view::SimdError>
where
    T: Scalar + core::ops::Mul<Output = T> + core::ops::Add<Output = T>,
    A: SimdArch + SimdLoadStore<T> + SimdArith<T>,
{
    if rows.iter().any(|r| r.len() != dst.len()) {
        return Err(hermes_simd_core::view::SimdError::LengthMismatch);
    }
    let mut i = 0;
    if N <= 3 {
        let width = A::LANE_COUNT;
        while dst.len() - i >= width {
            // SAFETY: private dispatch follows equal-length validation. Each
            // unaligned load/store covers one complete vector within that length.
            unsafe {
                let mut product = A::splat(c);
                for row in rows {
                    product = A::mul(product, A::load_unaligned(row.as_ptr().add(i)));
                }
                let out = dst.as_mut_ptr().add(i);
                A::store_unaligned(out, A::add(A::load_unaligned(out), product));
            }
            i += width;
        }
    }
    for (j, value) in dst.iter_mut().enumerate().skip(i) {
        let product = rows.iter().fold(c, |p, row| p * row[j]);
        *value += product;
    }
    Ok(())
}

macro_rules! segment_impl {
    ($ty:ty) => {
        impl SegmentProduct for $ty {
            #[inline]
            fn segment_add<const N: usize>(
                c: Self,
                rows: [&[Self]; N],
                dst: &mut [Self],
            ) -> Result<(), hermes_simd_core::view::SimdError> {
                dispatch_segment::<Self, N>(c, rows, dst)
            }
        }
    };
}
segment_impl!(f32);
segment_impl!(f64);

#[cfg(test)]
mod segment_tests;
