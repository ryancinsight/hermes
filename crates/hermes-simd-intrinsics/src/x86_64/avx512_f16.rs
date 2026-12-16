//! AVX-512 f16 hardware kernel.
//!
//! 32-lane binary16 arithmetic on AVX512FP16 (`__m512h`):
//! `_mm512_add_ph` / `_mm512_sub_ph` / `_mm512_mul_ph` /
//! `_mm512_fmadd_ph` and their predicated forms execute the arithmetic
//! core (add/sub/mul/fmadd, their masked forms, masked load/store, and
//! the horizontal reductions) in hardware whenever AVX512FP16 is
//! present. Kernels probe the extension at the operation boundary;
//! direct (non-dispatched) use retains the probe per operation.
//!
//! Hosts with AVX-512F but without AVX512FP16 (e.g. Skylake-X, Ice Lake
//! Server, Zen 4) fall back to the per-lane Eunomia software operations.
//! The fallback is bit-identical to the native path for every
//! elementwise operation — each is a single binary16 rounding under
//! both. `fmadd` is `_mm512_fmadd_ph` or `F16::scalar_fmadd`, both one
//! rounding of the exact `a·b+c`, so `fmadd(40, 60.625, 2^-14)` is 2426
//! on every host. The reductions evaluate the *same* documented
//! association with scalar adds, so the reduction partition below is a
//! property of this kernel, not of the host it happens to run on.
//!
//! # Reduction partition (the contract)
//!
//! `sum_reduce` is the halving tree: at each level lane `i` is paired
//! with lane `i + width/2`. Staged for 32 lanes, with every add a single
//! binary16 rounding:
//!
//! ```text
//! s_i = v_i + v_{i+16}                                   (i < 16)
//! t_i = s_i + s_{i+8}                                    (i < 8)
//! sum_reduce(v) = ((t_0 + t_4) + (t_2 + t_6)) + ((t_1 + t_5) + (t_3 + t_7))
//! ```
//!
//! `masked_sum_reduce` applies the same tree to the mask-zeroed vector
//! (inactive lanes contribute `+0`). The sequential fold is *not* used
//! anywhere in this kernel: the partition is what a consumer of the
//! reduction observes, so it is fixed here rather than left to
//! whichever fold a given host would have run.
//!
//! # Stable-intrinsics bridging
//!
//! The `__m512h` arithmetic intrinsics used here are stable, but the
//! `ph` load/store intrinsics (`_mm512_loadu_ph`, `_mm512_storeu_ph`)
//! are still unstable (`stdarch_x86_avx512_f16`) and stdarch has no
//! `ph` compress/expand at all. Loads and stores therefore bridge
//! through the integer domain (`_mm512_loadu_si512` +
//! `_mm512_castsi512_ph`, and inverses; masked load/store through the
//! AVX512BW `epi16` forms). Eunomia `F16` is `#[repr(transparent)]`
//! over `u16`, so the bridge is exact and free. Compress/expand and
//! gather — data movement with no `ph` form — remain the plain 32-lane
//! array form, as in the other F16 kernels. NaN payload bits on the
//! native path follow the hardware quieting convention, as with every
//! native backend.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::Avx512;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use eunomia::{NumericElement, F16};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use hermes_simd_core::kernel::BackendKernel;

/// True when AVX512FP16 may be entered.
///
/// Under `std` this is the (std-cached) runtime probe; without `std` it
/// falls back to the compile-time target-feature state. Only direct
/// backend use calls this probe.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn avx512fp16_available() -> bool {
    #[cfg(feature = "std")]
    {
        std::is_x86_feature_detected!("avx512fp16")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "avx512fp16")
    }
}

/// True when AVX512VL may be entered (the 128/256-bit `ph` forms used
/// by the reduction tree). Probed exactly like
/// [`avx512fp16_available`].
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn avx512vl_available() -> bool {
    #[cfg(feature = "std")]
    {
        std::is_x86_feature_detected!("avx512vl")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "avx512vl")
    }
}

/// True when AVX512BW may be entered (the `epi16` masked load/store
/// forms). Probed exactly like [`avx512fp16_available`].
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn avx512bw_available() -> bool {
    #[cfg(feature = "std")]
    {
        std::is_x86_feature_detected!("avx512bw")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "avx512bw")
    }
}

/// The documented `sum_reduce` partition evaluated with scalar adds
/// (see the module doc's staged form). Used on hosts without
/// AVX512FP16, where it reproduces the native tree's association
/// exactly (every add is one binary16 rounding under both evaluations).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn sum_tree(v: &[F16; 32]) -> F16 {
    let s: [F16; 16] = core::array::from_fn(|i| v[i] + v[i + 16]);
    let t: [F16; 8] = core::array::from_fn(|i| s[i] + s[i + 8]);
    ((t[0] + t[4]) + (t[2] + t[6])) + ((t[1] + t[5]) + (t[3] + t[7]))
}

/// AVX512FP16 hardware inner kernels.
///
/// Each bridges the array form to `__m512h` through the integer domain
/// (see the module doc's bridging note), applies the native
/// instruction, and bridges back.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod fp16 {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::{
        __m128h, __m256h, __m512h, __mmask32, _mm256_add_ph, _mm256_castph256_ph128,
        _mm256_castph_si256, _mm256_castsi256_ph, _mm256_extracti128_si256, _mm512_add_ph,
        _mm512_castph512_ph256, _mm512_castph_si512, _mm512_castsi512_ph,
        _mm512_extracti64x4_epi64, _mm512_fmadd_ph, _mm512_loadu_si512, _mm512_mask3_fmadd_ph,
        _mm512_mask_add_ph, _mm512_mask_loadu_epi16, _mm512_mask_mul_ph, _mm512_mask_storeu_epi16,
        _mm512_maskz_add_ph, _mm512_mul_ph, _mm512_setzero_ph, _mm512_storeu_si512, _mm512_sub_ph,
        _mm_add_ph, _mm_castph_si128, _mm_castsi128_ph, _mm_extract_epi16, _mm_srli_si128,
    };
    use eunomia::F16;

    /// # Safety
    /// Caller must ensure `avx512fp16` is supported, via the
    /// operation-boundary probe.
    #[inline]
    #[target_feature(enable = "avx512fp16")]
    unsafe fn load(v: &[F16; 32]) -> __m512h {
        let p = v.as_ptr().cast();
        _mm512_castsi512_ph(_mm512_loadu_si512(p))
    }

    /// # Safety
    /// Same ISA precondition as [`load`].
    #[inline]
    #[target_feature(enable = "avx512fp16")]
    unsafe fn store(v: __m512h) -> [F16; 32] {
        let mut out = [F16::ZERO; 32];
        let p = out.as_mut_ptr().cast();
        _mm512_storeu_si512(p, _mm512_castph_si512(v));
        out
    }

    fn mask_bits(mask: [bool; 32]) -> __mmask32 {
        let mut m: __mmask32 = 0;
        for i in 0..32 {
            if mask[i] {
                m |= 1 << i;
            }
        }
        m
    }

    /// The halving-tree reduction over a register, returning lane 0.
    ///
    /// The 512→256 and 256→128 steps pair lane `i` with lane `i + 16`
    /// and `i + 8` by adding the register's two halves; the final
    /// 128-bit stage pairs by strides 4, 2, 1 with byte-shift shuffles
    /// in the integer domain. This is the module doc's contract.
    ///
    /// # Safety
    /// Caller must ensure `avx512fp16` and `avx512vl` are supported.
    #[inline]
    #[target_feature(enable = "avx512fp16,avx512vl")]
    unsafe fn tree_reduce(v: __m512h) -> F16 {
        let hi256: __m256h =
            _mm256_castsi256_ph(_mm512_extracti64x4_epi64(_mm512_castph_si512(v), 1));
        let s16: __m256h = _mm256_add_ph(_mm512_castph512_ph256(v), hi256);
        let hi128: __m128h =
            _mm_castsi128_ph(_mm256_extracti128_si256(_mm256_castph_si256(s16), 1));
        let s8: __m128h = _mm_add_ph(_mm256_castph256_ph128(s16), hi128);
        let c1 = _mm_add_ph(
            s8,
            _mm_castsi128_ph(_mm_srli_si128::<8>(_mm_castph_si128(s8))),
        );
        let c2 = _mm_add_ph(
            c1,
            _mm_castsi128_ph(_mm_srli_si128::<4>(_mm_castph_si128(c1))),
        );
        let c3 = _mm_add_ph(
            c2,
            _mm_castsi128_ph(_mm_srli_si128::<2>(_mm_castph_si128(c2))),
        );
        F16::from_bits(_mm_extract_epi16::<0>(_mm_castph_si128(c3)) as u16)
    }

    /// # Safety
    /// Caller must ensure `avx512fp16` support.
    #[inline]
    #[target_feature(enable = "avx512fp16")]
    pub(super) unsafe fn add(a: [F16; 32], b: [F16; 32]) -> [F16; 32] {
        store(_mm512_add_ph(load(&a), load(&b)))
    }

    /// # Safety
    /// Caller must ensure `avx512fp16` support.
    #[inline]
    #[target_feature(enable = "avx512fp16")]
    pub(super) unsafe fn sub(a: [F16; 32], b: [F16; 32]) -> [F16; 32] {
        store(_mm512_sub_ph(load(&a), load(&b)))
    }

    /// # Safety
    /// Caller must ensure `avx512fp16` support.
    #[inline]
    #[target_feature(enable = "avx512fp16")]
    pub(super) unsafe fn mul(a: [F16; 32], b: [F16; 32]) -> [F16; 32] {
        store(_mm512_mul_ph(load(&a), load(&b)))
    }

    /// # Safety
    /// Caller must ensure `avx512fp16` support.
    #[inline]
    #[target_feature(enable = "avx512fp16")]
    pub(super) unsafe fn fmadd(a: [F16; 32], b: [F16; 32], c: [F16; 32]) -> [F16; 32] {
        store(_mm512_fmadd_ph(load(&a), load(&b), load(&c)))
    }

    /// # Safety
    /// Caller must ensure `avx512fp16` support.
    #[inline]
    #[target_feature(enable = "avx512fp16")]
    pub(super) unsafe fn masked_add(
        a: [F16; 32],
        b: [F16; 32],
        mask: [bool; 32],
        src: [F16; 32],
    ) -> [F16; 32] {
        store(_mm512_mask_add_ph(
            load(&src),
            mask_bits(mask),
            load(&a),
            load(&b),
        ))
    }

    /// # Safety
    /// Caller must ensure `avx512fp16` support.
    #[inline]
    #[target_feature(enable = "avx512fp16")]
    pub(super) unsafe fn masked_mul(
        a: [F16; 32],
        b: [F16; 32],
        mask: [bool; 32],
        src: [F16; 32],
    ) -> [F16; 32] {
        store(_mm512_mask_mul_ph(
            load(&src),
            mask_bits(mask),
            load(&a),
            load(&b),
        ))
    }

    /// # Safety
    /// Caller must ensure `avx512fp16` support.
    #[inline]
    #[target_feature(enable = "avx512fp16")]
    pub(super) unsafe fn masked_fmadd(
        a: [F16; 32],
        b: [F16; 32],
        c: [F16; 32],
        mask: [bool; 32],
    ) -> [F16; 32] {
        // The mask3 form merges from the third operand, so inactive
        // lanes retain the addend `c` — the trait's masked-FMA contract.
        store(_mm512_mask3_fmadd_ph(
            load(&a),
            load(&b),
            load(&c),
            mask_bits(mask),
        ))
    }

    /// # Safety
    /// Caller must ensure `avx512fp16` and `avx512vl` support.
    #[inline]
    #[target_feature(enable = "avx512fp16,avx512vl")]
    pub(super) unsafe fn sum_reduce(v: [F16; 32]) -> F16 {
        tree_reduce(load(&v))
    }

    /// # Safety
    /// Caller must ensure `avx512fp16` and `avx512vl` support.
    #[inline]
    #[target_feature(enable = "avx512fp16,avx512vl")]
    pub(super) unsafe fn masked_sum_reduce(v: [F16; 32], mask: [bool; 32]) -> F16 {
        let kept = _mm512_maskz_add_ph(mask_bits(mask), load(&v), _mm512_setzero_ph());
        tree_reduce(kept)
    }

    /// # Safety
    /// Caller must ensure `avx512fp16` and `avx512bw` support, and that
    /// `ptr` is valid for reading the mask's active lanes.
    #[inline]
    #[target_feature(enable = "avx512fp16,avx512bw")]
    pub(super) unsafe fn masked_load(
        ptr: *const F16,
        mask: [bool; 32],
        src: [F16; 32],
    ) -> [F16; 32] {
        let p = ptr.cast();
        let loaded = _mm512_mask_loadu_epi16(_mm512_castph_si512(load(&src)), mask_bits(mask), p);
        store(_mm512_castsi512_ph(loaded))
    }

    /// # Safety
    /// Caller must ensure `avx512fp16` and `avx512bw` support, and that
    /// `ptr` is valid for writing the mask's active lanes.
    #[inline]
    #[target_feature(enable = "avx512fp16,avx512bw")]
    pub(super) unsafe fn masked_store(ptr: *mut F16, mask: [bool; 32], val: [F16; 32]) {
        let p = ptr.cast();
        _mm512_mask_storeu_epi16(p, mask_bits(mask), _mm512_castph_si512(load(&val)));
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl BackendKernel<F16> for Avx512 {
    type Vector = [F16; 32];
    type Mask = [bool; 32];
    type IndexVector = [i32; 32];
    const LANE_COUNT: usize = 32;
    const UNROLL_FACTOR: usize = 4;

    #[inline(always)]
    unsafe fn load_aligned(ptr: *const F16) -> Self::Vector {
        let mut v = [F16::ZERO; 32];
        core::ptr::copy_nonoverlapping(ptr, v.as_mut_ptr(), 32);
        v
    }

    #[inline(always)]
    unsafe fn load_unaligned(ptr: *const F16) -> Self::Vector {
        let mut v = [F16::ZERO; 32];
        core::ptr::copy_nonoverlapping(ptr, v.as_mut_ptr(), 32);
        v
    }

    #[inline(always)]
    unsafe fn store_aligned(ptr: *mut F16, val: Self::Vector) {
        core::ptr::copy_nonoverlapping(val.as_ptr(), ptr, 32);
    }

    #[inline(always)]
    unsafe fn store_unaligned(ptr: *mut F16, val: Self::Vector) {
        core::ptr::copy_nonoverlapping(val.as_ptr(), ptr, 32);
    }

    #[inline(always)]
    unsafe fn add(a: Self::Vector, b: Self::Vector) -> Self::Vector {
        if avx512fp16_available() {
            // SAFETY: the probe confirms AVX512FP16 support.
            return unsafe { fp16::add(a, b) };
        }
        core::array::from_fn(|i| a[i] + b[i])
    }

    #[inline(always)]
    unsafe fn mul(a: Self::Vector, b: Self::Vector) -> Self::Vector {
        if avx512fp16_available() {
            // SAFETY: the probe confirms AVX512FP16 support.
            return unsafe { fp16::mul(a, b) };
        }
        core::array::from_fn(|i| a[i] * b[i])
    }

    #[inline(always)]
    unsafe fn sub(a: Self::Vector, b: Self::Vector) -> Self::Vector {
        if avx512fp16_available() {
            // SAFETY: the probe confirms AVX512FP16 support.
            return unsafe { fp16::sub(a, b) };
        }
        core::array::from_fn(|i| a[i] - b[i])
    }

    #[inline(always)]
    unsafe fn fmadd(a: Self::Vector, b: Self::Vector, c: Self::Vector) -> Self::Vector {
        if avx512fp16_available() {
            // SAFETY: the probe confirms AVX512FP16 support.
            return unsafe { fp16::fmadd(a, b, c) };
        }
        core::array::from_fn(|i| a[i].scalar_fmadd(b[i], c[i]))
    }

    #[inline(always)]
    unsafe fn sum_reduce(v: Self::Vector) -> F16 {
        if avx512fp16_available() && avx512vl_available() {
            // SAFETY: the probes confirm AVX512FP16 and AVX512VL support.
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
        if avx512fp16_available() && avx512bw_available() {
            // SAFETY: the probes confirm AVX512FP16 and AVX512BW support;
            // the caller preserves the pointer contract for active lanes.
            return unsafe { fp16::masked_load(ptr, mask, src) };
        }
        core::array::from_fn(|i| if mask[i] { *ptr.add(i) } else { src[i] })
    }

    #[inline(always)]
    unsafe fn masked_store_unaligned(ptr: *mut F16, mask: Self::Mask, val: Self::Vector) {
        if avx512fp16_available() && avx512bw_available() {
            // SAFETY: the probes confirm AVX512FP16 and AVX512BW support;
            // the caller preserves the pointer contract for active lanes.
            unsafe { fp16::masked_store(ptr, mask, val) };
            return;
        }
        for i in 0..32 {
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
        if avx512fp16_available() {
            // SAFETY: the probe confirms AVX512FP16 support.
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
        if avx512fp16_available() {
            // SAFETY: the probe confirms AVX512FP16 support.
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
        if avx512fp16_available() {
            // SAFETY: the probe confirms AVX512FP16 support.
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
        if avx512fp16_available() && avx512vl_available() {
            // SAFETY: the probes confirm AVX512FP16 and AVX512VL support.
            return unsafe { fp16::masked_sum_reduce(v, mask) };
        }
        let kept: [F16; 32] = core::array::from_fn(|i| if mask[i] { v[i] } else { F16::ZERO });
        sum_tree(&kept)
    }

    #[inline(always)]
    unsafe fn compress(src: Self::Vector, mask: Self::Mask) -> Self::Vector {
        let mut out = [F16::ZERO; 32];
        let mut k = 0;
        for i in 0..32 {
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
        for i in 0..32 {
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
        debug_assert_eq!(bits.len(), 32);
        core::array::from_fn(|i| bits[i])
    }

    #[inline(always)]
    unsafe fn leading_k_mask(k: usize) -> Self::Mask {
        core::array::from_fn(|i| i < k)
    }

    #[inline(always)]
    unsafe fn zero() -> Self::Vector {
        [F16::ZERO; 32]
    }

    #[inline(always)]
    unsafe fn splat(val: F16) -> Self::Vector {
        [val; 32]
    }

    #[inline(always)]
    unsafe fn mask_to_bitmask(mask: Self::Mask) -> u64 {
        let mut m = 0u64;
        for i in 0..32 {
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

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use std::eprintln;

    /// Adversarial 32-lane operand pair, extending the AVX2 F16C test
    /// set: subnormals, signed zeros, max-normal (overflow candidates),
    /// min-subnormal (underflow candidates), round-to-even tie
    /// candidates, and mixed signs. Infinities are excluded — an
    /// `inf + -inf` lane would make the result a NaN whose payload is
    /// the hardware quieting convention, not a bitwise contract.
    fn operands() -> ([F16; 32], [F16; 32]) {
        let bits_a: [u16; 32] = [
            0x0000, 0x8000, 0x0001, 0x03FF, 0x0400, 0x7BFF, 0xFBFF, 0x3C00, 0x3C01, 0x4248, 0xC248,
            0x0002, 0x7800, 0xF800, 0x1000, 0x5640, 0x2E66, 0xAE66, 0x07FF, 0x83FF, 0x4A00, 0xCA00,
            0x1C00, 0x9C00, 0x0003, 0x8003, 0x63D0, 0xE3D0, 0x3555, 0xB555, 0x7BFE, 0xFBFE,
        ];
        let bits_b: [u16; 32] = [
            0x3C00, 0x3C00, 0x0001, 0x0002, 0x7BFF, 0x7BFF, 0x3800, 0x3C01, 0x3C01, 0x4248, 0x4248,
            0x03FF, 0x7800, 0x3400, 0x9000, 0xD640, 0x3C00, 0xBC00, 0x0004, 0x0400, 0x2A00, 0xAA00,
            0x5C00, 0xDC00, 0x0001, 0x0001, 0x23D0, 0xA3D0, 0x4AAB, 0xCAAB, 0x3800, 0xB800,
        ];
        (bits_a.map(F16::from_bits), bits_b.map(F16::from_bits))
    }

    /// `fmadd` operands. Lane 0 is `fmadd(40, 60.625, 2^-14)`, whose
    /// addend is not `b`. The other lanes keep `c = b`.
    fn fmadd_operands() -> ([F16; 32], [F16; 32], [F16; 32]) {
        let (mut a, mut b) = operands();
        let mut c = b;
        a[0] = F16::from_bits(0x5100);
        b[0] = F16::from_bits(0x5394);
        c[0] = F16::from_bits(0x0400);
        (a, b, c)
    }

    /// The native AVX512FP16 arithmetic must be bitwise-equal to
    /// Eunomia's single binary16 rounding, lane by lane (the Scalar
    /// kernel is 8 lanes wide, so it cannot be invoked on a 32-lane
    /// vector directly). `fmadd` rounds the exact `a·b+c` once. The
    /// witness lane is checked on every host. The full native compare
    /// skips (with a notice) only on a host without AVX512FP16, where
    /// it would be comparing the software fallback to itself.
    #[test]
    fn native_arithmetic_matches_scalar_bitwise() {
        let (a, b) = operands();
        let (fa, fb, fc) = fmadd_operands();
        // SAFETY: `Avx512::fmadd` probes AVX512FP16 and uses `scalar_fmadd`
        // when the extension is absent. The operands are plain values.
        let fma = unsafe { <Avx512 as BackendKernel<F16>>::fmadd(fa, fb, fc) };
        assert_eq!(fma[0].to_bits(), 0x68BD, "fmadd(40, 60.625, 2^-14)");
        let doubled = F16::from_f32(fa[0].to_f32().mul_add(fb[0].to_f32(), fc[0].to_f32()));
        assert_eq!(
            doubled.to_bits(),
            0x68BC,
            "fixture must show the double rounding"
        );
        assert_ne!(fma[0].to_bits(), doubled.to_bits());

        if !avx512fp16_available() {
            eprintln!("skipping native compare: host lacks avx512fp16");
            return;
        }

        // SAFETY: avx512fp16 confirmed above; array operands are plain values.
        let (hw_add, hw_sub, hw_mul, hw_fma) = unsafe {
            (
                <Avx512 as BackendKernel<F16>>::add(a, b),
                <Avx512 as BackendKernel<F16>>::sub(a, b),
                <Avx512 as BackendKernel<F16>>::mul(a, b),
                <Avx512 as BackendKernel<F16>>::fmadd(fa, fb, fc),
            )
        };

        for i in 0..32 {
            let sw_add = a[i] + b[i];
            let sw_sub = a[i] - b[i];
            let sw_mul = a[i] * b[i];
            let sw_fma = fa[i].scalar_fmadd(fb[i], fc[i]);
            assert_eq!(hw_add[i].to_bits(), sw_add.to_bits(), "add lane {i}");
            assert_eq!(hw_sub[i].to_bits(), sw_sub.to_bits(), "sub lane {i}");
            assert_eq!(hw_mul[i].to_bits(), sw_mul.to_bits(), "mul lane {i}");
            assert_eq!(hw_fma[i].to_bits(), sw_fma.to_bits(), "fmadd lane {i}");
        }
    }

    /// NaN operands must produce NaN (payload bits are the hardware
    /// quieting convention, deliberately not asserted — same contract
    /// as the native f32/f64 backends).
    #[test]
    fn native_arithmetic_propagates_nan() {
        if !avx512fp16_available() {
            eprintln!("skipping: host lacks avx512fp16");
            return;
        }
        let a = [F16::NAN; 32];
        let b = [F16::from_f32(1.0); 32];
        // SAFETY: avx512fp16 confirmed above.
        let out = unsafe { <Avx512 as BackendKernel<F16>>::add(a, b) };
        assert!(out.iter().all(|x| x.is_nan()), "NaN must propagate");
    }

    /// Independent scalar transcription of the documented partition
    /// (the module doc's staged form).
    fn documented_tree(v: &[F16; 32]) -> F16 {
        let s: [F16; 16] = core::array::from_fn(|i| v[i] + v[i + 16]);
        let t: [F16; 8] = core::array::from_fn(|i| s[i] + s[i + 8]);
        ((t[0] + t[4]) + (t[2] + t[6])) + ((t[1] + t[5]) + (t[3] + t[7]))
    }

    fn sequential_fold(v: &[F16; 32]) -> F16 {
        v.iter().copied().fold(F16::ZERO, |acc, x| acc + x)
    }

    /// `sum_reduce` follows the documented halving tree on every host —
    /// natively where AVX512FP16+VL exist, by the same association in
    /// the fallback where they do not. The fixture discriminates: the
    /// tree cancels the ±4096 pair (lanes 0 and 16, paired at the first
    /// level) before the ones are summed (result 30), while a
    /// sequential fold absorbs fifteen ones into 4096 and the
    /// cancellation then discards them (result 15).
    #[test]
    fn sum_reduce_follows_the_documented_tree_partition() {
        let mut v = [F16::from_f32(1.0); 32];
        v[0] = F16::from_f32(4096.0);
        v[16] = F16::from_f32(-4096.0);

        assert_eq!(
            sequential_fold(&v).to_bits(),
            F16::from_f32(15.0).to_bits(),
            "fixture must discriminate tree from sequential fold"
        );
        // SAFETY: array operand is a plain value.
        let got = unsafe { <Avx512 as BackendKernel<F16>>::sum_reduce(v) };
        assert_eq!(got.to_bits(), documented_tree(&v).to_bits());
        assert_eq!(got.to_bits(), F16::from_f32(30.0).to_bits());

        // A rounding-sensitive fixture: mixed magnitudes where the
        // association changes which intermediate roundings occur.
        let (w, _) = operands();
        // SAFETY: array operand is a plain value.
        let got = unsafe { <Avx512 as BackendKernel<F16>>::sum_reduce(w) };
        assert_eq!(got.to_bits(), documented_tree(&w).to_bits());
    }

    /// `masked_sum_reduce` is the same tree over the mask-zeroed vector.
    #[test]
    fn masked_sum_reduce_follows_the_documented_tree_partition() {
        let mut v = [F16::from_f32(1.0); 32];
        v[0] = F16::from_f32(4096.0);
        v[16] = F16::from_f32(-4096.0);
        let mut mask = [true; 32];
        mask[16] = false;

        let kept: [F16; 32] = core::array::from_fn(|i| if mask[i] { v[i] } else { F16::ZERO });
        // SAFETY: array operands are plain values.
        let got = unsafe { <Avx512 as BackendKernel<F16>>::masked_sum_reduce(v, mask) };
        assert_eq!(got.to_bits(), documented_tree(&kept).to_bits());
    }
}
