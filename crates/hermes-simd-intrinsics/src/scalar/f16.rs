//! Fallback scalar f16 kernel.
//!
//! All SIMD operations degenerate to element-wise scalar loops over Eunomia's
//! native binary16 type. This is the universal fallback when no hardware SIMD
//! feature is active.

use crate::Scalar;
use eunomia::{NumericElement, F16};
use hermes_simd_core::kernel::BackendKernel;

impl BackendKernel<F16> for Scalar {
    type Vector = [F16; 8];
    type Mask = [bool; 8];
    type IndexVector = [i32; 8];
    const LANE_COUNT: usize = 8;
    const UNROLL_FACTOR: usize = 4;

    #[inline(always)]
    unsafe fn load_aligned(ptr: *const F16) -> Self::Vector {
        let mut v = [F16::ZERO; 8];
        core::ptr::copy_nonoverlapping(ptr, v.as_mut_ptr(), 8);
        v
    }

    #[inline(always)]
    unsafe fn load_unaligned(ptr: *const F16) -> Self::Vector {
        let mut v = [F16::ZERO; 8];
        core::ptr::copy_nonoverlapping(ptr, v.as_mut_ptr(), 8);
        v
    }

    #[inline(always)]
    unsafe fn store_aligned(ptr: *mut F16, val: Self::Vector) {
        core::ptr::copy_nonoverlapping(val.as_ptr(), ptr, 8);
    }

    #[inline(always)]
    unsafe fn store_unaligned(ptr: *mut F16, val: Self::Vector) {
        core::ptr::copy_nonoverlapping(val.as_ptr(), ptr, 8);
    }

    #[inline(always)]
    unsafe fn add(a: Self::Vector, b: Self::Vector) -> Self::Vector {
        core::array::from_fn(|i| a[i] + b[i])
    }

    #[inline(always)]
    unsafe fn mul(a: Self::Vector, b: Self::Vector) -> Self::Vector {
        core::array::from_fn(|i| a[i] * b[i])
    }

    #[inline(always)]
    unsafe fn sub(a: Self::Vector, b: Self::Vector) -> Self::Vector {
        core::array::from_fn(|i| a[i] - b[i])
    }

    #[inline(always)]
    unsafe fn fmadd(a: Self::Vector, b: Self::Vector, c: Self::Vector) -> Self::Vector {
        core::array::from_fn(|i| a[i].scalar_fmadd(b[i], c[i]))
    }

    #[inline(always)]
    unsafe fn sum_reduce(v: Self::Vector) -> F16 {
        v.iter().copied().fold(F16::ZERO, |acc, x| acc + x)
    }

    // -----------------------------------------------------------------------
    // Masked load / store
    // -----------------------------------------------------------------------

    #[inline(always)]
    unsafe fn masked_load_unaligned(
        ptr: *const F16,
        mask: Self::Mask,
        src: Self::Vector,
    ) -> Self::Vector {
        core::array::from_fn(|i| if mask[i] { *ptr.add(i) } else { src[i] })
    }

    #[inline(always)]
    unsafe fn masked_store_unaligned(ptr: *mut F16, mask: Self::Mask, val: Self::Vector) {
        for i in 0..8 {
            if mask[i] {
                *ptr.add(i) = val[i];
            }
        }
    }

    // -----------------------------------------------------------------------
    // Masked arithmetic
    // -----------------------------------------------------------------------

    #[inline(always)]
    unsafe fn masked_add(
        a: Self::Vector,
        b: Self::Vector,
        mask: Self::Mask,
        src: Self::Vector,
    ) -> Self::Vector {
        core::array::from_fn(|i| if mask[i] { a[i] + b[i] } else { src[i] })
    }

    #[inline(always)]
    unsafe fn masked_mul(
        a: Self::Vector,
        b: Self::Vector,
        mask: Self::Mask,
        src: Self::Vector,
    ) -> Self::Vector {
        core::array::from_fn(|i| if mask[i] { a[i] * b[i] } else { src[i] })
    }

    #[inline(always)]
    unsafe fn masked_fmadd(
        a: Self::Vector,
        b: Self::Vector,
        c: Self::Vector,
        mask: Self::Mask,
    ) -> Self::Vector {
        core::array::from_fn(|i| {
            if mask[i] {
                a[i].scalar_fmadd(b[i], c[i])
            } else {
                c[i]
            }
        })
    }

    #[inline(always)]
    unsafe fn masked_sum_reduce(v: Self::Vector, mask: Self::Mask) -> F16 {
        let mut s = F16::ZERO;
        for i in 0..8 {
            if mask[i] {
                s += v[i];
            }
        }
        s
    }

    // -----------------------------------------------------------------------
    // Compress / Expand
    // -----------------------------------------------------------------------

    #[inline(always)]
    unsafe fn compress(src: Self::Vector, mask: Self::Mask) -> Self::Vector {
        let mut out = [F16::ZERO; 8];
        let mut k = 0;
        for i in 0..8 {
            if mask[i] {
                out[k] = src[i];
                k += 1;
            }
        }
        out
    }

    #[inline(always)]
    unsafe fn expand(src: Self::Vector, mask: Self::Mask, fill: Self::Vector) -> Self::Vector {
        let mut out = fill;
        let mut k = 0;
        for i in 0..8 {
            if mask[i] {
                out[i] = src[k];
                k += 1;
            }
        }
        out
    }

    // -----------------------------------------------------------------------
    // Gather
    // -----------------------------------------------------------------------

    #[inline(always)]
    unsafe fn gather(base: *const F16, indices: Self::IndexVector) -> Self::Vector {
        core::array::from_fn(|i| *base.add(indices[i] as usize))
    }

    #[inline(always)]
    unsafe fn gather_masked(
        base: *const F16,
        indices: Self::IndexVector,
        mask: Self::Mask,
        src: Self::Vector,
    ) -> Self::Vector {
        core::array::from_fn(|i| {
            if mask[i] {
                *base.add(indices[i] as usize)
            } else {
                src[i]
            }
        })
    }

    // -----------------------------------------------------------------------
    // Mask construction
    // -----------------------------------------------------------------------

    #[inline(always)]
    unsafe fn mask_from_bools(bits: &[bool]) -> Self::Mask {
        debug_assert_eq!(bits.len(), 8);
        core::array::from_fn(|i| bits[i])
    }

    #[inline(always)]
    unsafe fn leading_k_mask(k: usize) -> Self::Mask {
        core::array::from_fn(|i| i < k)
    }

    // -----------------------------------------------------------------------
    // Broadcast / zero
    // -----------------------------------------------------------------------

    #[inline(always)]
    unsafe fn zero() -> Self::Vector {
        [F16::ZERO; 8]
    }

    #[inline(always)]
    unsafe fn splat(val: F16) -> Self::Vector {
        [val; 8]
    }

    #[inline(always)]
    unsafe fn mask_to_bitmask(mask: Self::Mask) -> u64 {
        let mut m = 0u64;
        for i in 0..8 {
            if mask[i] {
                m |= 1u64 << i;
            }
        }
        m
    }

    #[inline(always)]
    unsafe fn mask_to_vector(mask: Self::Mask) -> Self::Vector {
        core::array::from_fn(|i| {
            if mask[i] {
                F16::from_bits(0xFFFF)
            } else {
                F16::ZERO
            }
        })
    }

    #[inline(always)]
    unsafe fn vector_to_mask(v: Self::Vector) -> Self::Mask {
        // Bit 15 is the sign bit of a binary16 lane; testing it rather than
        // comparing against `F16::ZERO` keeps the all-ones comparison result
        // (a NaN bit pattern) from failing a floating-point equality test.
        core::array::from_fn(|i| (v[i].to_bits() >> 15) != 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Single binary16 rounding of `a·b+c`, including the ties where an f32
    /// FMA followed by a narrowing conversion returns the other neighbor.
    #[test]
    fn scalar_fmadd_rounds_the_fused_sum_once() {
        // (bits a, bits b, bits c, single-rounded bits)
        let cases: [(u16, u16, u16, u16); 5] = [
            // 40 * 60.625 + 2^-14 = 2425 + 2^-14 → 2426, not the f32 path's 2424.
            (0x5100, 0x5394, 0x0400, 0x68BD),
            // Exact tie 2425 rounds to even (2424).
            (0x5100, 0x5394, 0x0000, 0x68BC),
            // Negative image of the first witness.
            (0xD100, 0x5394, 0x8400, 0xE8BD),
            // Exact sum just below a tie. The f32 path lands on the tie and
            // rounds to even (0x3E02); one rounding selects 0x3E01.
            (0x3E00, 0x3C01, 0x8001, 0x3E01),
            // 1.015625 * 1.03125 + 2^-24.
            (0x3C10, 0x3C20, 0x0001, 0x3C31),
        ];
        for (ab, bb, cb, expect) in cases {
            let (a, b, c) = (F16::from_bits(ab), F16::from_bits(bb), F16::from_bits(cb));
            assert_eq!(
                a.scalar_fmadd(b, c).to_bits(),
                expect,
                "scalar_fmadd({ab:#06x}, {bb:#06x}, {cb:#06x})"
            );
            let doubled = F16::from_f32(a.to_f32().mul_add(b.to_f32(), c.to_f32()));
            if expect == 0x68BD || expect == 0xE8BD || expect == 0x3E01 || expect == 0x3C31 {
                assert_ne!(
                    doubled.to_bits(),
                    expect,
                    "double rounding must disagree on ({ab:#06x}, {bb:#06x}, {cb:#06x})"
                );
            }
        }

        let witness = [F16::from_bits(0x5100); 8];
        let factor = [F16::from_bits(0x5394); 8];
        let addend = [F16::from_bits(0x0400); 8];
        // SAFETY: the Scalar kernel has no ISA precondition.
        let got = unsafe { <Scalar as BackendKernel<F16>>::fmadd(witness, factor, addend) };
        assert!(got.iter().all(|lane| lane.to_bits() == 0x68BD));
    }
}
