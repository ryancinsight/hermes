//! Reduction capability facet for a SIMD backend.

use crate::kernel::BackendKernel;
use crate::private::Sealed;
use crate::scalar::Scalar;

use super::storage::SimdStorage;

/// Backend capability for horizontal and masked numeric reductions.
pub trait SimdReduce<T: Scalar>: SimdStorage<T> + Sealed {
    /// Sums all lanes.
    ///
    /// # Safety
    /// The backend's target features must be available.
    unsafe fn sum_reduce(v: Self::Vector) -> T;

    /// Widened, scaled L2 block reduction.
    ///
    /// # Safety
    /// Same contract as [`BackendKernel::wide_l2_sum`].
    unsafe fn wide_l2_sum(data: &[T], factor: f64) -> f64
    where
        T: crate::scalar::FloatElement;

    /// Write normalized values into the output buffer.
    ///
    /// # Safety
    /// Same contract as [`BackendKernel::wide_l2_write`].
    unsafe fn wide_l2_write(
        data: &[T],
        out: &mut [core::mem::MaybeUninit<T>],
        factor: f64,
        inv_root: f64,
    ) where
        T: crate::scalar::FloatElement;


    /// Sums active lanes and ignores inactive lanes.
    ///
    /// # Safety
    /// The backend's target features must be available.
    unsafe fn masked_sum_reduce(v: Self::Vector, mask: Self::Mask) -> T;

    /// Reduces all lanes to their minimum.
    ///
    /// # Safety
    /// The backend's target features must be available.
    unsafe fn min_reduce(v: Self::Vector) -> T;

    /// Reduces all lanes to their maximum.
    ///
    /// # Safety
    /// The backend's target features must be available.
    unsafe fn max_reduce(v: Self::Vector) -> T;
}

impl<T: Scalar, A: BackendKernel<T>> SimdReduce<T> for A {
    unsafe fn wide_l2_sum(data: &[T], factor: f64) -> f64
    where
        T: crate::scalar::FloatElement,
    {
        // SAFETY: inherited backend feature proof.
        unsafe { <A as BackendKernel<T>>::wide_l2_sum(data, factor) }
    }

    unsafe fn wide_l2_write(
        data: &[T],
        out: &mut [core::mem::MaybeUninit<T>],
        factor: f64,
        inv_root: f64,
    ) where
        T: crate::scalar::FloatElement,
    {
        // SAFETY: inherited feature and buffer contracts.
        unsafe { <A as BackendKernel<T>>::wide_l2_write(data, out, factor, inv_root) }
    }

    unsafe fn sum_reduce(v: Self::Vector) -> T {
        <A as BackendKernel<T>>::sum_reduce(v)
    }

    unsafe fn masked_sum_reduce(v: Self::Vector, mask: Self::Mask) -> T {
        <A as BackendKernel<T>>::masked_sum_reduce(v, mask)
    }

    unsafe fn min_reduce(v: Self::Vector) -> T {
        <A as BackendKernel<T>>::min_reduce(v)
    }

    unsafe fn max_reduce(v: Self::Vector) -> T {
        <A as BackendKernel<T>>::max_reduce(v)
    }
}
