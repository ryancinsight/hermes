//! Raw-byte horizontal popcount reductions.
//!
//! Popcount is defined on the raw bit pattern of each element, so all four
//! entry points reinterpret the slices as `&[u8]` and dispatch to the backend's
//! wide-lane byte popcount kernel (`Arch::popcount_bytes*`). Accumulating
//! directly in wide integer lanes eliminates per-type overflow and precision
//! loss for narrow integers (`i8`, `I8`, `i16`, `I16`) and floating-point types
//! (`F16`, `Bf16`, `f32`).

use crate::align::Alignment;
use crate::arch::SimdArch;
use crate::execution::ExecutionMode;
use crate::kernel::{SimdArith, SimdBitwise, SimdCompare, SimdLoadStore, SimdMask, SimdReduce};
use crate::scalar::Scalar;
use crate::view::{SimdError, SimdView};

/// Reinterpret a slice of sealed [`Scalar`] elements as raw bytes.
#[inline(always)]
fn as_raw_bytes<T: Scalar>(data: &[T]) -> &[u8] {
    const {
        assert!(core::mem::size_of::<T>() == T::BYTE_WIDTH);
    }
    // SAFETY: `T` implements the sealed `eunomia::NumericElement` trait, whose
    // representations are plain numeric values without uninitialized padding
    // bytes, and the compile-time assertion above pins `size_of::<T>()` to
    // `T::BYTE_WIDTH`. `size_of_val(data)` is guaranteed `<= isize::MAX` and
    // aligned to `u8`.
    unsafe { core::slice::from_raw_parts(data.as_ptr().cast::<u8>(), core::mem::size_of_val(data)) }
}

impl<
        'a,
        T: 'a,
        Arch: SimdArch
            + SimdLoadStore<T>
            + SimdArith<T>
            + SimdBitwise<T>
            + SimdCompare<T>
            + SimdMask<T>
            + SimdReduce<T>,
        Align: Alignment,
        Mode: ExecutionMode,
        Ref: 'a,
    > SimdView<'a, T, Arch, Align, Mode, Ref>
where
    T: Scalar,
{
    /// Computes the horizontal sum of population counts of all elements.
    #[inline]
    #[must_use]
    pub fn reduce_popcount(&self) -> usize {
        // SAFETY: holding a `SimdView` guarantees `Arch` is executable on this host.
        unsafe { Arch::popcount_bytes(as_raw_bytes(self.as_slice())) }
    }

    /// Computes the horizontal sum of population counts of `self[i] & other[i]`.
    ///
    /// # Errors
    /// Returns [`SimdError::LengthMismatch`] if slice lengths differ.
    #[inline]
    pub fn reduce_popcount_and<ORef>(
        &self,
        other: &SimdView<'_, T, Arch, Align, Mode, ORef>,
    ) -> Result<usize, SimdError>
    where
        ORef: 'a,
    {
        crate::view::check_lengths_equal(self.len(), other.len())?;
        // SAFETY: holding a `SimdView` guarantees `Arch` is executable on this host.
        Ok(unsafe {
            Arch::popcount_bytes_and(
                as_raw_bytes(self.as_slice()),
                as_raw_bytes(other.as_slice()),
            )
        })
    }

    /// Computes the horizontal sum of population counts of `self[i] | other[i]`.
    ///
    /// # Errors
    /// Returns [`SimdError::LengthMismatch`] if slice lengths differ.
    #[inline]
    pub fn reduce_popcount_or<ORef>(
        &self,
        other: &SimdView<'_, T, Arch, Align, Mode, ORef>,
    ) -> Result<usize, SimdError>
    where
        ORef: 'a,
    {
        crate::view::check_lengths_equal(self.len(), other.len())?;
        // SAFETY: holding a `SimdView` guarantees `Arch` is executable on this host.
        Ok(unsafe {
            Arch::popcount_bytes_or(
                as_raw_bytes(self.as_slice()),
                as_raw_bytes(other.as_slice()),
            )
        })
    }

    /// Computes the horizontal sum of population counts of `self[i] ^ other[i]`.
    ///
    /// # Errors
    /// Returns [`SimdError::LengthMismatch`] if slice lengths differ.
    #[inline]
    pub fn reduce_popcount_xor<ORef>(
        &self,
        other: &SimdView<'_, T, Arch, Align, Mode, ORef>,
    ) -> Result<usize, SimdError>
    where
        ORef: 'a,
    {
        crate::view::check_lengths_equal(self.len(), other.len())?;
        // SAFETY: holding a `SimdView` guarantees `Arch` is executable on this host.
        Ok(unsafe {
            Arch::popcount_bytes_xor(
                as_raw_bytes(self.as_slice()),
                as_raw_bytes(other.as_slice()),
            )
        })
    }
}
