//! `AArch64` NEON f16 hardware kernel.
//!
//! 8-lane binary16 arithmetic on the NEON FP16 extension (`FEAT_FP16`):
//! `vaddq_f16` / `vsubq_f16` / `vmulq_f16` / `vfmaq_f16` execute the
//! arithmetic core (add/sub/mul/fmadd, their masked forms, and the
//! horizontal reductions) in hardware whenever the extension is present.
//! Kernels probe the extension once at the operation boundary; direct
//! (non-dispatched) use retains the probe per operation.
//!
//! Hosts without `FEAT_FP16` (pre-ARMv8.2 cores and v8.2 cores where the
//! optional extension is absent) fall back to the per-lane Eunomia software
//! operations. The fallback is bit-identical to the native path for every
//! elementwise operation — each is a single binary16 rounding under both.
//! `fmadd` is `vfmaq_f16` or `F16::scalar_fmadd`, both one rounding of the
//! exact `a·b+c`, so `fmadd(40, 60.625, 2^-14)` is 2426 on every host.
//! The reductions evaluate the *same* documented association with scalar
//! adds, so the reduction partition below is a property of this kernel,
//! not of the host it happens to run on.
//!
//! # Reduction partition (the contract)
//!
//! `sum_reduce` is the halving tree: at each level lane `i` is paired with
//! lane `i + width/2`, so for 8 lanes
//!
//! ```text
//! sum_reduce(v) = ((v0 + v4) + (v2 + v6)) + ((v1 + v5) + (v3 + v7))
//! ```
//!
//! with every add a single binary16 rounding. `masked_sum_reduce` applies
//! the same tree to the mask-zeroed vector (inactive lanes contribute
//! `+0`). The sequential fold is *not* used anywhere in this kernel: the
//! partition is what a consumer of the reduction observes, so it is fixed
//! here rather than left to whichever fold a given host would have run.
//!
//! # Stable-intrinsics bridging
//!
//! The `float16x8_t` arithmetic intrinsics used here are stable, but every
//! stdarch intrinsic whose signature names the primitive `f16` type
//! (`vld1q_f16`, `vst1q_f16`, `vdupq_n_f16`, `vgetq_lane_f16`) is still
//! unstable (`stdarch_neon_f16`). Loads, stores, splats and lane extraction
//! therefore bridge through the `u16` forms (`vld1q_u16` +
//! `vreinterpretq_f16_u16`, and inverses). Eunomia `F16` is
//! `#[repr(transparent)]` over `u16`, so the bridge is exact and free.
//!
//! Everything outside the arithmetic core (masked load/store, gather,
//! compress, expand, mask construction) is data movement and remains the
//! plain 8-lane array form — the same division the AVX2 F16 kernel uses.
//! NaN payload bits on the native path follow the hardware quieting
//! convention, as with every native backend.

#[cfg(target_arch = "aarch64")]
use crate::Neon;
#[cfg(target_arch = "aarch64")]
use eunomia::{NumericElement, F16};
#[cfg(target_arch = "aarch64")]
use hermes_simd_core::kernel::BackendKernel;

/// True when the NEON FP16 extension may be entered.
///
/// Under `std` this is the (std-cached) runtime probe; without `std` it
/// falls back to the compile-time target-feature state. Only direct
/// backend use calls this probe; dispatched kernels enter through the
/// same boundary the AVX2 F16C kernel uses.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn fp16_available() -> bool {
    #[cfg(feature = "std")]
    {
        std::arch::is_aarch64_feature_detected!("fp16")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "fp16")
    }
}

/// The documented `sum_reduce` partition evaluated with scalar adds:
/// the halving tree `((v0 + v4) + (v2 + v6)) + ((v1 + v5) + (v3 + v7))`.
/// Used on hosts without `FEAT_FP16`, where it reproduces the native
/// tree's association exactly (every add is one binary16 rounding under
/// both evaluations).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn sum_tree(v: &[F16; 8]) -> F16 {
    let t = [v[0] + v[4], v[1] + v[5], v[2] + v[6], v[3] + v[7]];
    (t[0] + t[2]) + (t[1] + t[3])
}

/// NEON FP16 hardware inner kernels.
///
/// Each bridges the array form to `float16x8_t` through the `u16`
/// reinterpret forms (see the module doc's bridging note), applies the
/// native instruction, and bridges back.
#[cfg(target_arch = "aarch64")]
mod fp16 {
    use core::arch::aarch64::{
        float16x4_t, float16x8_t, uint16x8_t, vadd_f16, vaddq_f16, vbslq_f16, vdupq_n_u16,
        vext_u16, vfmaq_f16, vget_high_f16, vget_lane_u16, vget_low_f16, vld1q_u16, vmulq_f16,
        vpadd_f16, vreinterpret_f16_u16, vreinterpret_u16_f16, vreinterpretq_f16_u16,
        vreinterpretq_u16_f16, vst1q_u16, vsubq_f16,
    };
    use eunomia::F16;

    /// # Safety
    /// Caller must ensure `neon` and `fp16` are supported, via the
    /// operation-boundary probe.
    #[inline]
    #[target_feature(enable = "neon,fp16")]
    unsafe fn load(v: &[F16; 8]) -> float16x8_t {
        vreinterpretq_f16_u16(vld1q_u16(v.as_ptr().cast()))
    }

    /// # Safety
    /// Same ISA precondition as [`load`].
    #[inline]
    #[target_feature(enable = "neon,fp16")]
    unsafe fn store(v: float16x8_t) -> [F16; 8] {
        let mut out = [F16::ZERO; 8];
        vst1q_u16(out.as_mut_ptr().cast(), vreinterpretq_u16_f16(v));
        out
    }

    /// # Safety
    /// Same ISA precondition as [`load`].
    #[inline]
    #[target_feature(enable = "neon,fp16")]
    unsafe fn mask_bits(mask: [bool; 8]) -> uint16x8_t {
        let lanes: [u16; 8] = core::array::from_fn(|i| if mask[i] { u16::MAX } else { 0 });
        vld1q_u16(lanes.as_ptr())
    }

    /// The halving-tree reduction over a register, returning lane 0.
    ///
    /// Association: fold the high half onto the low half (`v + v[4..]`),
    /// then pair by stride 2 (`vext` brings lanes 2,3 alongside 0,1),
    /// then the adjacent pairwise add. This is the module doc's contract:
    /// `((v0 + v4) + (v2 + v6)) + ((v1 + v5) + (v3 + v7))`.
    ///
    /// # Safety
    /// Same ISA precondition as [`load`].
    #[inline]
    #[target_feature(enable = "neon,fp16")]
    unsafe fn tree_reduce(v: float16x8_t) -> F16 {
        let t: float16x4_t = vadd_f16(vget_low_f16(v), vget_high_f16(v));
        let t_bits = vreinterpret_u16_f16(t);
        let s = vadd_f16(t, vreinterpret_f16_u16(vext_u16::<2>(t_bits, t_bits)));
        let p = vpadd_f16(s, s);
        F16::from_bits(vget_lane_u16::<0>(vreinterpret_u16_f16(p)))
    }

    /// # Safety
    /// Caller must ensure `neon` + `fp16` support.
    #[inline]
    #[target_feature(enable = "neon,fp16")]
    pub(super) unsafe fn add(a: [F16; 8], b: [F16; 8]) -> [F16; 8] {
        store(vaddq_f16(load(&a), load(&b)))
    }

    /// # Safety
    /// Caller must ensure `neon` + `fp16` support.
    #[inline]
    #[target_feature(enable = "neon,fp16")]
    pub(super) unsafe fn sub(a: [F16; 8], b: [F16; 8]) -> [F16; 8] {
        store(vsubq_f16(load(&a), load(&b)))
    }

    /// # Safety
    /// Caller must ensure `neon` + `fp16` support.
    #[inline]
    #[target_feature(enable = "neon,fp16")]
    pub(super) unsafe fn mul(a: [F16; 8], b: [F16; 8]) -> [F16; 8] {
        store(vmulq_f16(load(&a), load(&b)))
    }

    /// # Safety
    /// Caller must ensure `neon` + `fp16` support.
    #[inline]
    #[target_feature(enable = "neon,fp16")]
    pub(super) unsafe fn fmadd(a: [F16; 8], b: [F16; 8], c: [F16; 8]) -> [F16; 8] {
        // `vfmaq_f16(acc, x, y)` computes `acc + x * y`.
        store(vfmaq_f16(load(&c), load(&a), load(&b)))
    }

    /// # Safety
    /// Caller must ensure `neon` + `fp16` support.
    #[inline]
    #[target_feature(enable = "neon,fp16")]
    pub(super) unsafe fn masked_add(
        a: [F16; 8],
        b: [F16; 8],
        mask: [bool; 8],
        src: [F16; 8],
    ) -> [F16; 8] {
        let sum = vaddq_f16(load(&a), load(&b));
        store(vbslq_f16(mask_bits(mask), sum, load(&src)))
    }

    /// # Safety
    /// Caller must ensure `neon` + `fp16` support.
    #[inline]
    #[target_feature(enable = "neon,fp16")]
    pub(super) unsafe fn masked_mul(
        a: [F16; 8],
        b: [F16; 8],
        mask: [bool; 8],
        src: [F16; 8],
    ) -> [F16; 8] {
        let product = vmulq_f16(load(&a), load(&b));
        store(vbslq_f16(mask_bits(mask), product, load(&src)))
    }

    /// # Safety
    /// Caller must ensure `neon` + `fp16` support.
    #[inline]
    #[target_feature(enable = "neon,fp16")]
    pub(super) unsafe fn masked_fmadd(
        a: [F16; 8],
        b: [F16; 8],
        c: [F16; 8],
        mask: [bool; 8],
    ) -> [F16; 8] {
        let vc = load(&c);
        let fused = vfmaq_f16(vc, load(&a), load(&b));
        // Merge source for inactive lanes is the addend `c`.
        store(vbslq_f16(mask_bits(mask), fused, vc))
    }

    /// # Safety
    /// Caller must ensure `neon` + `fp16` support.
    #[inline]
    #[target_feature(enable = "neon,fp16")]
    pub(super) unsafe fn sum_reduce(v: [F16; 8]) -> F16 {
        tree_reduce(load(&v))
    }

    /// # Safety
    /// Caller must ensure `neon` + `fp16` support.
    #[inline]
    #[target_feature(enable = "neon,fp16")]
    pub(super) unsafe fn masked_sum_reduce(v: [F16; 8], mask: [bool; 8]) -> F16 {
        let zero = vreinterpretq_f16_u16(vdupq_n_u16(0));
        let kept = vbslq_f16(mask_bits(mask), load(&v), zero);
        tree_reduce(kept)
    }
}

#[cfg(target_arch = "aarch64")]
impl BackendKernel<F16> for Neon {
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
        if fp16_available() {
            // SAFETY: the probe confirms the FP16 extension; NEON is
            // baseline-mandatory on AArch64.
            return unsafe { fp16::add(a, b) };
        }
        core::array::from_fn(|i| a[i] + b[i])
    }

    #[inline(always)]
    unsafe fn mul(a: Self::Vector, b: Self::Vector) -> Self::Vector {
        if fp16_available() {
            // SAFETY: the probe confirms the FP16 extension.
            return unsafe { fp16::mul(a, b) };
        }
        core::array::from_fn(|i| a[i] * b[i])
    }

    #[inline(always)]
    unsafe fn sub(a: Self::Vector, b: Self::Vector) -> Self::Vector {
        if fp16_available() {
            // SAFETY: the probe confirms the FP16 extension.
            return unsafe { fp16::sub(a, b) };
        }
        core::array::from_fn(|i| a[i] - b[i])
    }

    #[inline(always)]
    unsafe fn fmadd(a: Self::Vector, b: Self::Vector, c: Self::Vector) -> Self::Vector {
        if fp16_available() {
            // SAFETY: the probe confirms the FP16 extension.
            return unsafe { fp16::fmadd(a, b, c) };
        }
        core::array::from_fn(|i| a[i].scalar_fmadd(b[i], c[i]))
    }

    #[inline(always)]
    unsafe fn sum_reduce(v: Self::Vector) -> F16 {
        if fp16_available() {
            // SAFETY: the probe confirms the FP16 extension.
            return unsafe { fp16::sum_reduce(v) };
        }
        sum_tree(&v)
    }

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

    #[inline(always)]
    unsafe fn masked_add(
        a: Self::Vector,
        b: Self::Vector,
        mask: Self::Mask,
        src: Self::Vector,
    ) -> Self::Vector {
        if fp16_available() {
            // SAFETY: the probe confirms the FP16 extension.
            return unsafe { fp16::masked_add(a, b, mask, src) };
        }
        core::array::from_fn(|i| if mask[i] { a[i] + b[i] } else { src[i] })
    }

    #[inline(always)]
    unsafe fn masked_mul(
        a: Self::Vector,
        b: Self::Vector,
        mask: Self::Mask,
        src: Self::Vector,
    ) -> Self::Vector {
        if fp16_available() {
            // SAFETY: the probe confirms the FP16 extension.
            return unsafe { fp16::masked_mul(a, b, mask, src) };
        }
        core::array::from_fn(|i| if mask[i] { a[i] * b[i] } else { src[i] })
    }

    #[inline(always)]
    unsafe fn masked_fmadd(
        a: Self::Vector,
        b: Self::Vector,
        c: Self::Vector,
        mask: Self::Mask,
    ) -> Self::Vector {
        if fp16_available() {
            // SAFETY: the probe confirms the FP16 extension.
            return unsafe { fp16::masked_fmadd(a, b, c, mask) };
        }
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
        if fp16_available() {
            // SAFETY: the probe confirms the FP16 extension.
            return unsafe { fp16::masked_sum_reduce(v, mask) };
        }
        let kept: [F16; 8] = core::array::from_fn(|i| if mask[i] { v[i] } else { F16::ZERO });
        sum_tree(&kept)
    }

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

    #[inline(always)]
    unsafe fn mask_from_bools(bits: &[bool]) -> Self::Mask {
        debug_assert_eq!(bits.len(), 8);
        core::array::from_fn(|i| bits[i])
    }

    #[inline(always)]
    unsafe fn leading_k_mask(k: usize) -> Self::Mask {
        core::array::from_fn(|i| i < k)
    }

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

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::*;
    use crate::Scalar;
    use std::eprintln;

    /// Adversarial 8-lane operand pair, in the style of the AVX2 F16C
    /// tests: subnormals, signed zeros, max-normal (overflow candidates),
    /// min-subnormal (underflow candidates), round-to-even tie candidates,
    /// and mixed signs.
    fn operands() -> ([F16; 8], [F16; 8]) {
        let bits_a: [u16; 8] = [
            0x0000, 0x8000, 0x0001, 0x03FF, 0x0400, 0x7BFF, 0xFBFF, 0x3C00,
        ];
        let bits_b: [u16; 8] = [
            0x3C00, 0x3C00, 0x0001, 0x0002, 0x7BFF, 0x7BFF, 0x3800, 0x3C01,
        ];
        (bits_a.map(F16::from_bits), bits_b.map(F16::from_bits))
    }

    /// `fmadd` operands. Lane 0 is `fmadd(40, 60.625, 2^-14)`, whose exact
    /// sum sits just above the 2424/2426 tie. `c` is not `b` on that lane;
    /// the other lanes keep `c = b`.
    fn fmadd_operands() -> ([F16; 8], [F16; 8], [F16; 8]) {
        let (mut a, mut b) = operands();
        let mut c = b;
        a[0] = F16::from_bits(0x5100);
        b[0] = F16::from_bits(0x5394);
        c[0] = F16::from_bits(0x0400);
        (a, b, c)
    }

    /// The native FP16 arithmetic must be bitwise-equal to the Scalar
    /// kernel on every finite pattern: each operation is a single binary16
    /// rounding under both, and `fmadd` rounds the exact `a·b+c` once
    /// (not an f32 FMA followed by a narrowing conversion). The witness
    /// lane is checked on every host. The full native compare skips (with
    /// a notice) only on a host without `FEAT_FP16`, where it would be
    /// comparing the software fallback to itself.
    #[test]
    fn native_arithmetic_matches_scalar_bitwise() {
        let (a, b) = operands();
        let (fa, fb, fc) = fmadd_operands();
        // SAFETY: `Neon::fmadd` probes `FEAT_FP16` and uses `scalar_fmadd`
        // when the extension is absent. The operands are plain values.
        let fma = unsafe { <Neon as BackendKernel<F16>>::fmadd(fa, fb, fc) };
        assert_eq!(fma[0].to_bits(), 0x68BD, "fmadd(40, 60.625, 2^-14)");
        let doubled = F16::from_f32(fa[0].to_f32().mul_add(fb[0].to_f32(), fc[0].to_f32()));
        assert_eq!(
            doubled.to_bits(),
            0x68BC,
            "fixture must show the double rounding"
        );
        assert_ne!(fma[0].to_bits(), doubled.to_bits());

        if !fp16_available() {
            eprintln!("skipping native compare: host lacks the NEON FP16 extension");
            return;
        }

        // SAFETY: fp16 confirmed above; array operands are plain values.
        let (hw_add, hw_sub, hw_mul, hw_fma) = unsafe {
            (
                <Neon as BackendKernel<F16>>::add(a, b),
                <Neon as BackendKernel<F16>>::sub(a, b),
                <Neon as BackendKernel<F16>>::mul(a, b),
                <Neon as BackendKernel<F16>>::fmadd(fa, fb, fc),
            )
        };
        // SAFETY: the Scalar kernel requires no ISA feature.
        let (sw_add, sw_sub, sw_mul, sw_fma) = unsafe {
            (
                <Scalar as BackendKernel<F16>>::add(a, b),
                <Scalar as BackendKernel<F16>>::sub(a, b),
                <Scalar as BackendKernel<F16>>::mul(a, b),
                <Scalar as BackendKernel<F16>>::fmadd(fa, fb, fc),
            )
        };

        for i in 0..8 {
            assert_eq!(hw_add[i].to_bits(), sw_add[i].to_bits(), "add lane {i}");
            assert_eq!(hw_sub[i].to_bits(), sw_sub[i].to_bits(), "sub lane {i}");
            assert_eq!(hw_mul[i].to_bits(), sw_mul[i].to_bits(), "mul lane {i}");
            assert_eq!(hw_fma[i].to_bits(), sw_fma[i].to_bits(), "fmadd lane {i}");
        }
    }

    /// NaN operands must produce NaN (payload bits are the hardware
    /// quieting convention, deliberately not asserted — same contract as
    /// the native f32/f64 backends).
    #[test]
    fn native_arithmetic_propagates_nan() {
        if !fp16_available() {
            eprintln!("skipping: host lacks the NEON FP16 extension");
            return;
        }
        let a = [F16::NAN; 8];
        let b = [F16::from_f32(1.0); 8];
        // SAFETY: fp16 confirmed above.
        let out = unsafe { <Neon as BackendKernel<F16>>::add(a, b) };
        assert!(out.iter().all(|x| x.is_nan()), "NaN must propagate");
    }

    /// Independent scalar transcription of the documented partition:
    /// `((v0 + v4) + (v2 + v6)) + ((v1 + v5) + (v3 + v7))`.
    fn documented_tree(v: &[F16; 8]) -> F16 {
        let t = [v[0] + v[4], v[1] + v[5], v[2] + v[6], v[3] + v[7]];
        (t[0] + t[2]) + (t[1] + t[3])
    }

    fn sequential_fold(v: &[F16; 8]) -> F16 {
        v.iter().copied().fold(F16::ZERO, |acc, x| acc + x)
    }

    /// `sum_reduce` follows the documented halving tree on every host —
    /// natively where `FEAT_FP16` exists, by the same association in the
    /// fallback where it does not. The fixture discriminates: the tree
    /// cancels the ±4096 pair before the ones are summed (result 6),
    /// while a sequential fold absorbs the ones into 4096 first and the
    /// cancellation then discards them (result 3).
    #[test]
    fn sum_reduce_follows_the_documented_tree_partition() {
        let mut v = [F16::from_f32(1.0); 8];
        v[0] = F16::from_f32(4096.0);
        v[4] = F16::from_f32(-4096.0);

        assert_eq!(
            sequential_fold(&v).to_bits(),
            F16::from_f32(3.0).to_bits(),
            "fixture must discriminate tree from sequential fold"
        );
        // SAFETY: array operand is a plain value.
        let got = unsafe { <Neon as BackendKernel<F16>>::sum_reduce(v) };
        assert_eq!(got.to_bits(), documented_tree(&v).to_bits());
        assert_eq!(got.to_bits(), F16::from_f32(6.0).to_bits());

        // A rounding-sensitive fixture: mixed magnitudes where the
        // association changes which intermediate roundings occur.
        let w: [F16; 8] = [
            0x7BFF, 0x0001, 0x3C00, 0x3555, 0xC248, 0x0002, 0x5640, 0x8001,
        ]
        .map(F16::from_bits);
        // SAFETY: array operand is a plain value.
        let got = unsafe { <Neon as BackendKernel<F16>>::sum_reduce(w) };
        assert_eq!(got.to_bits(), documented_tree(&w).to_bits());
    }

    /// `masked_sum_reduce` is the same tree over the mask-zeroed vector.
    #[test]
    fn masked_sum_reduce_follows_the_documented_tree_partition() {
        let mut v = [F16::from_f32(1.0); 8];
        v[0] = F16::from_f32(4096.0);
        v[4] = F16::from_f32(-4096.0);
        let mut mask = [true; 8];
        mask[4] = false;

        let kept: [F16; 8] = core::array::from_fn(|i| if mask[i] { v[i] } else { F16::ZERO });
        // SAFETY: array operands are plain values.
        let got = unsafe { <Neon as BackendKernel<F16>>::masked_sum_reduce(v, mask) };
        assert_eq!(got.to_bits(), documented_tree(&kept).to_bits());
    }
}
