//! AVX2 f16 SIMD kernel: F16C hardware-conversion arithmetic core with a
//! documented software fallback.
//!
//! AVX2 lacks native f16 vector *arithmetic*; x86 provides only the f16↔f32
//! conversions (`vcvtph2ps`/`vcvtps2ph`, the F16C feature). Binary16 add, sub,
//! and mul round once, and a binary32 intermediate cannot change that rounding
//! (`24 >= 2 * 11 + 2`), so those methods are convert→AVX-op→convert and match
//! Eunomia on every numeric value. Fused multiply-add is not in that class:
//! an f32 FMA followed by a narrowing conversion double-rounds. `fmadd`
//! therefore keeps the f32 FMA and replaces a lane with `F16::scalar_fmadd`
//! when the binary32 result is a binary16 midpoint or lies in the binary16
//! subnormal band — the lanes where the two roundings can disagree.
//! `fmadd(40, 60.625, 2^-14)` is 2426 on this path and on the software
//! fallback. NaN payload bits follow the hardware quieting convention, as
//! with every native backend. Dispatched kernels probe F16C once at the
//! operation boundary and enter a complete `avx2,fma,f16c` target-feature
//! frame. Direct AVX2 F16 values retain a per-operation cached probe and
//! software fallback, preserving safe execution on AVX2 hosts without F16C.
//!
//! Reductions: `sum_reduce` is the halving tree — pair lane `i` with lane
//! `i + 8`, then `i + 4`, then `i + 2`, then `i + 1`, every add a single
//! binary16 rounding — and `masked_sum_reduce` is the same tree over the
//! mask-zeroed vector. AVX2 has no binary16 arithmetic unit, so the tree is
//! evaluated with Eunomia scalar adds; the partition is nevertheless this
//! kernel's contract (it is *not* the sequential fold), matching the native
//! F16 kernels' partition shape.
//!
//! Everything outside the arithmetic core (loads, masks, gather, compress) is
//! conversion-free and remains the plain 16-lane array form.

mod frame;

#[doc(hidden)]
pub use frame::{Avx2FrameKernel, Avx2FrameScalar};

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::Avx2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use eunomia::{NumericElement, F16};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use hermes_simd_core::kernel::BackendKernel;

/// Internal AVX2 frame whose F16C requirement is proven by dispatch.
///
/// This marker never enters the public backend surface. It exists so a
/// dispatched kernel and a directly constructed [`Avx2`] value can retain
/// different arithmetic preconditions without a per-operation branch.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[derive(Clone, Copy)]
struct Avx2F16c;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl hermes_simd_core::arch::SimdArch for Avx2F16c {
    const NAME: &'static str = "avx2";
    const REGISTER_WIDTH_BITS: u32 = 256;
    const ISA_FAMILY: hermes_simd_core::arch::IsaFamily = hermes_simd_core::arch::IsaFamily::X86;
    const FMA_THROUGHPUT_HINT: u32 = 4;

    #[inline(always)]
    fn is_runtime_supported() -> bool {
        true
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl hermes_simd_core::private::Sealed for Avx2F16c {}

/// True when the F16C + FMA hardware-conversion path may be entered.
///
/// Under `std` this is the cached runtime probe (a relaxed atomic load after
/// first use); without `std` it falls back to the compile-time target-feature
/// state. Only direct backend use calls this probe; the private dispatched
/// frame carries the boundary proof in its type and therefore reports support
/// without repeating detection inside views or arithmetic operations.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn f16c_fma_available() -> bool {
    #[cfg(feature = "std")]
    {
        std::is_x86_feature_detected!("f16c") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(all(target_feature = "f16c", target_feature = "fma"))
    }
}

/// F16C hardware-conversion inner kernels.
///
/// Add, sub, and mul convert the 16 f16 lanes to two 8-lane f32 registers
/// (`vcvtph2ps`), apply the AVX op, and round back (`vcvtps2ph`,
/// round-to-nearest-even — the same rounding `F16::from_f32` implements).
/// [`fmadd`] does that conversion and then restores a single
/// binary16 rounding on the lanes where the narrowing would drop a residual.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod f16c {
    use eunomia::{NumericElement, F16};

    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::{
        __m128, __m128i, __m256, _mm256_add_ps, _mm256_castps256_ps128, _mm256_cvtph_ps,
        _mm256_cvtps_ph, _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_mul_ps, _mm256_sub_ps,
        _mm_and_si128, _mm_castps_si128, _mm_castsi128_ps, _mm_cmpeq_epi32, _mm_cmpgt_epi32,
        _mm_loadu_si128, _mm_movemask_ps, _mm_or_si128, _mm_set1_epi32, _mm_setzero_si128,
        _mm_storeu_si128, _MM_FROUND_TO_NEAREST_INT,
    };

    // `vcvtps2ph` immediate: bits 1:0 = rounding (00 = nearest-even), bit 2 =
    // use-MXCSR (0 = use the immediate). `_MM_FROUND_NO_EXC` is not accepted —
    // the intrinsic's immediate range is the 3-bit field only.
    const ROUND_NEAREST: i32 = _MM_FROUND_TO_NEAREST_INT;

    /// Widen four binary16 lanes directly into four binary64 lanes.
    ///
    /// # Safety
    /// The caller proves AVX and F16C availability; each load is in bounds.
    #[target_feature(enable = "avx,f16c")]
    #[inline]
    pub(super) unsafe fn wide_l2_sum(data: &[F16], factor: f64) -> f64 {
        #[cfg(target_arch = "x86")]
        use core::arch::x86 as x;
        #[cfg(target_arch = "x86_64")]
        use core::arch::x86_64 as x;
        debug_assert_eq!(factor.to_bits(), 1.0_f64.to_bits());
        let mut acc = [x::_mm256_setzero_pd(); 4];
        let mut chunks = data.chunks_exact(16);
        for chunk in &mut chunks {
            let block: &[F16; 16] = chunk.try_into().expect("exact chunk");
            // Reuse the existing register-only conversion helper.
            let (lo, hi) = to_f32_halves(block);
            let widened = [
                x::_mm256_cvtps_pd(x::_mm256_castps256_ps128(lo)),
                x::_mm256_cvtps_pd(x::_mm256_extractf128_ps(lo, 1)),
                x::_mm256_cvtps_pd(x::_mm256_castps256_ps128(hi)),
                x::_mm256_cvtps_pd(x::_mm256_extractf128_ps(hi, 1)),
            ];
            for (a, value) in acc.iter_mut().zip(widened) {
                *a = x::_mm256_add_pd(*a, x::_mm256_mul_pd(value, value));
            }
        }
        let total = x::_mm256_add_pd(
            x::_mm256_add_pd(acc[0], acc[1]),
            x::_mm256_add_pd(acc[2], acc[3]),
        );
        let mut lanes = [0.0; 4];
        x::_mm256_storeu_pd(lanes.as_mut_ptr(), total);
        let mut sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
        for &x in chunks.remainder() {
            let value = f64::from(x.to_f32());
            sum += value * value;
        }
        sum
    }

    /// Write binary64 products directly to binary16 with midpoint repair.
    ///
    /// # Safety
    /// AVX and F16C must be available; output covers the entire input.
    #[target_feature(enable = "avx,f16c")]
    #[inline]
    pub(super) unsafe fn wide_l2_write(
        data: &[F16],
        out: &mut [core::mem::MaybeUninit<F16>],
        inv_root: f64,
    ) {
        #[cfg(target_arch = "x86")]
        use core::arch::x86 as x;
        #[cfg(target_arch = "x86_64")]
        use core::arch::x86_64 as x;
        let inv = x::_mm256_set1_pd(inv_root);
        let abs = x::_mm_set1_epi32(0x7fff_ffff);
        let mantissa = x::_mm_set1_epi32(0x1fff);
        let half_way = x::_mm_set1_epi32(0x1000);
        let normal_min = x::_mm_set1_epi32(0x3880_0000);
        let zero = x::_mm_setzero_si128();
        let mut chunks = data.chunks_exact(4);
        let mut targets = out[..data.len()].chunks_exact_mut(4);
        for (chunk, target) in (&mut chunks).zip(&mut targets) {
            // SAFETY: both slices contain four binary16 lanes (eight bytes).
            // The low-lane intrinsics accept unaligned addresses.
            #[expect(
                clippy::cast_ptr_alignment,
                reason = "low-lane loads and stores are unaligned"
            )]
            let input = x::_mm_loadl_epi64(chunk.as_ptr().cast::<x::__m128i>());
            let wide = x::_mm256_cvtps_pd(x::_mm_cvtph_ps(input));
            let product = x::_mm256_mul_pd(wide, inv);
            let single = x::_mm256_cvtpd_ps(product);
            let bits = x::_mm_and_si128(x::_mm_castps_si128(single), abs);
            let ties = x::_mm_cmpeq_epi32(x::_mm_and_si128(bits, mantissa), half_way);
            let small = x::_mm_andnot_si128(
                x::_mm_cmpeq_epi32(bits, zero),
                x::_mm_cmplt_epi32(bits, normal_min),
            );
            // A binary64 -> binary32 -> binary16 double rounding can only
            // disagree at a binary16 midpoint. Normal midpoints have these
            // low 13 bits; conservatively repair all nonzero subnormals.
            if x::_mm_movemask_ps(x::_mm_castsi128_ps(x::_mm_or_si128(ties, small))) != 0 {
                let mut values = [0.0; 4];
                x::_mm256_storeu_pd(values.as_mut_ptr(), product);
                for (dst, value) in target.iter_mut().zip(values) {
                    dst.write(F16::from_f64(value));
                }
            } else {
                let packed = x::_mm_cvtps_ph::<ROUND_NEAREST>(single);
                #[expect(
                    clippy::cast_ptr_alignment,
                    reason = "low-lane store accepts an unaligned F16 buffer"
                )]
                x::_mm_storel_epi64(target.as_mut_ptr().cast::<x::__m128i>(), packed);
            }
        }
        for (&value, dst) in chunks.remainder().iter().zip(targets.into_remainder()) {
            dst.write(F16::from_f64(f64::from(value.to_f32()) * inv_root));
        }
    }

    /// # Safety
    /// Caller must ensure `avx` and `f16c` are supported, either through the
    /// complete dispatch target frame or the direct-operation probe.
    #[inline]
    #[target_feature(enable = "avx,f16c")]
    unsafe fn to_f32_halves(v: &[F16; 16]) -> (__m256, __m256) {
        #[expect(
            clippy::cast_ptr_alignment,
            reason = "_mm_loadu_si128 accepts the deliberately unaligned F16 buffer"
        )]
        let p = v.as_ptr().cast::<__m128i>();
        (
            _mm256_cvtph_ps(_mm_loadu_si128(p)),
            _mm256_cvtph_ps(_mm_loadu_si128(p.add(1))),
        )
    }

    /// # Safety
    /// Same ISA precondition as [`to_f32_halves`].
    #[inline]
    #[target_feature(enable = "avx,f16c")]
    unsafe fn from_f32_halves(lo: __m256, hi: __m256) -> [F16; 16] {
        let mut out = [F16::ZERO; 16];
        #[expect(
            clippy::cast_ptr_alignment,
            reason = "_mm_storeu_si128 accepts the deliberately unaligned F16 buffer"
        )]
        let p = out.as_mut_ptr().cast::<__m128i>();
        _mm_storeu_si128(p, _mm256_cvtps_ph::<ROUND_NEAREST>(lo));
        _mm_storeu_si128(p.add(1), _mm256_cvtps_ph::<ROUND_NEAREST>(hi));
        out
    }

    /// # Safety
    /// Caller must ensure `avx` + `f16c` support.
    #[inline]
    #[target_feature(enable = "avx,f16c")]
    pub(super) unsafe fn add(a: [F16; 16], b: [F16; 16]) -> [F16; 16] {
        let (al, ah) = to_f32_halves(&a);
        let (bl, bh) = to_f32_halves(&b);
        from_f32_halves(_mm256_add_ps(al, bl), _mm256_add_ps(ah, bh))
    }

    /// # Safety
    /// Caller must ensure `avx` + `f16c` support.
    #[inline]
    #[target_feature(enable = "avx,f16c")]
    pub(super) unsafe fn sub(a: [F16; 16], b: [F16; 16]) -> [F16; 16] {
        let (al, ah) = to_f32_halves(&a);
        let (bl, bh) = to_f32_halves(&b);
        from_f32_halves(_mm256_sub_ps(al, bl), _mm256_sub_ps(ah, bh))
    }

    /// # Safety
    /// Caller must ensure `avx` + `f16c` support.
    #[inline]
    #[target_feature(enable = "avx,f16c")]
    pub(super) unsafe fn mul(a: [F16; 16], b: [F16; 16]) -> [F16; 16] {
        let (al, ah) = to_f32_halves(&a);
        let (bl, bh) = to_f32_halves(&b);
        from_f32_halves(_mm256_mul_ps(al, bl), _mm256_mul_ps(ah, bh))
    }

    /// One binary16 rounding of the exact `a·b + c`.
    ///
    /// The product of two binary16 values is exact in binary32 (an 11-bit by
    /// 11-bit significand, and the exponent stays inside the binary32 normal
    /// range). `_mm256_fmadd_ps` is therefore `RN_32(a·b+c)`. Narrowing that
    /// with `vcvtps2ph` equals `RN_16(a·b+c)` except where `RN_32` landed on a
    /// binary16 midpoint and the exact residual is nonzero: the conversion
    /// then resolves the tie to even after discarding the residual. Every
    /// binary16 midpoint in the normal range, including the overflow
    /// thresholds ±65520, is a binary32 number whose low 13 significand bits
    /// are `0x1000`. Subnormal binary16 ties are not in those 13 bits, so the
    /// whole open subnormal band is repaired as well. Repaired lanes take
    /// `F16::scalar_fmadd`, which rounds the exact fused sum once. NaN and
    /// infinity stay on the hardware conversion so payloads keep the hardware
    /// quieting convention.
    ///
    /// # Safety
    /// Caller must ensure `avx` + `f16c` + `fma` support.
    #[inline]
    #[target_feature(enable = "avx,f16c,fma")]
    pub(super) unsafe fn fmadd(a: [F16; 16], b: [F16; 16], c: [F16; 16]) -> [F16; 16] {
        let (al, ah) = to_f32_halves(&a);
        let (bl, bh) = to_f32_halves(&b);
        let (cl, ch) = to_f32_halves(&c);
        let lo = _mm256_fmadd_ps(al, bl, cl);
        let hi = _mm256_fmadd_ps(ah, bh, ch);
        let mut out = from_f32_halves(lo, hi);
        let lo_mask = fma_repair_mask(lo);
        let hi_mask = fma_repair_mask(hi);
        if lo_mask | hi_mask != 0 {
            apply_fma_repair(&mut out, 0, lo_mask, &a, &b, &c);
            apply_fma_repair(&mut out, 8, hi_mask, &a, &b, &c);
        }
        out
    }

    /// Bit `i` is set when lane `i` of `v` must not be narrowed from binary32.
    ///
    /// # Safety
    /// Caller must ensure `avx` support. The integer ops are in the AVX
    /// baseline.
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn fma_repair_mask(v: __m256) -> u8 {
        let lo = repair_mask128(_mm256_castps256_ps128(v));
        let hi = repair_mask128(_mm256_extractf128_ps(v, 1));
        lo | (hi << 4)
    }

    /// Four-lane form of [`fma_repair_mask`].
    ///
    /// # Safety
    /// Caller must ensure `avx` support.
    #[inline]
    #[target_feature(enable = "avx")]
    unsafe fn repair_mask128(v: __m128) -> u8 {
        // Binary16's smallest normal is `2^-14`, whose binary32 encoding is
        // `0x3880_0000`. A normal midpoint keeps 10 explicit bits and a tie
        // bit, so the low 13 bits of the binary32 significand are `0x1000`.
        let abs = _mm_and_si128(_mm_castps_si128(v), _mm_set1_epi32(0x7fff_ffff));
        let low = _mm_and_si128(abs, _mm_set1_epi32(0x1fff));
        let ties = _mm_cmpeq_epi32(low, _mm_set1_epi32(0x1000));
        let positive = _mm_cmpgt_epi32(abs, _mm_setzero_si128());
        let below_min_normal = _mm_cmpgt_epi32(_mm_set1_epi32(0x3880_0000), abs);
        let subnormal_band = _mm_and_si128(positive, below_min_normal);
        // Exponent field 255 is infinity or NaN (`abs >= 0x7f80_0000`).
        let finite = _mm_cmpgt_epi32(_mm_set1_epi32(0x7f80_0000), abs);
        let repair = _mm_and_si128(_mm_or_si128(ties, subnormal_band), finite);
        _mm_movemask_ps(_mm_castsi128_ps(repair)) as u8
    }

    /// Replace the lanes selected by `mask` with a single binary16 rounding.
    #[cold]
    #[inline(never)]
    fn apply_fma_repair(
        out: &mut [F16; 16],
        base: usize,
        mask: u8,
        a: &[F16; 16],
        b: &[F16; 16],
        c: &[F16; 16],
    ) {
        for i in 0..8 {
            if (mask >> i) & 1 == 1 {
                let lane = base + i;
                out[lane] = a[lane].scalar_fmadd(b[lane], c[lane]);
            }
        }
    }
}

/// The documented `sum_reduce` partition evaluated with scalar adds:
/// the halving tree over 16 lanes (pair lane `i` with `i + 8`, then
/// `i + 4`, then `i + 2`, then `i + 1`; every add is one binary16
/// rounding). See the module doc's reduction note.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn sum_tree(v: &[F16; 16]) -> F16 {
    let t: [F16; 8] = core::array::from_fn(|i| v[i] + v[i + 8]);
    let u: [F16; 4] = core::array::from_fn(|i| t[i] + t[i + 4]);
    let w: [F16; 2] = core::array::from_fn(|i| u[i] + u[i + 2]);
    w[0] + w[1]
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl BackendKernel<F16> for Avx2 {
    #[inline]
    unsafe fn wide_l2_write(
        data: &[F16],
        out: &mut [core::mem::MaybeUninit<F16>],
        factor: f64,
        inv_root: f64,
    ) {
        debug_assert_eq!(factor.to_bits(), 1.0_f64.to_bits());
        if f16c_fma_available() {
            // SAFETY: the existing probe proves the conversion features.
            unsafe { f16c::wide_l2_write(data, out, inv_root) };
        } else {
            for (dst, &x) in out.iter_mut().zip(data) {
                dst.write(F16::from_f64(f64::from(x.to_f32()) * inv_root));
            }
        }
    }

    #[inline]
    unsafe fn wide_l2_sum(data: &[F16], factor: f64) -> f64 {
        if f16c_fma_available() {
            // SAFETY: the existing runtime probe establishes AVX/F16C support.
            return unsafe { f16c::wide_l2_sum(data, factor) };
        }
        let mut sum = 0.0;
        for &x in data {
            let value = f64::from(x.to_f32()) * factor;
            sum += value * value;
        }
        sum
    }

    type Vector = [F16; 16];
    type Mask = [bool; 16];
    type IndexVector = [i32; 16];
    const LANE_COUNT: usize = 16;
    const REQUIRES_F16C: bool = true;
    const UNROLL_FACTOR: usize = 4;

    #[inline(always)]
    unsafe fn load_aligned(ptr: *const F16) -> Self::Vector {
        let mut v = [F16::ZERO; 16];
        core::ptr::copy_nonoverlapping(ptr, v.as_mut_ptr(), 16);
        v
    }

    #[inline(always)]
    unsafe fn load_unaligned(ptr: *const F16) -> Self::Vector {
        let mut v = [F16::ZERO; 16];
        core::ptr::copy_nonoverlapping(ptr, v.as_mut_ptr(), 16);
        v
    }

    #[inline(always)]
    unsafe fn store_aligned(ptr: *mut F16, val: Self::Vector) {
        core::ptr::copy_nonoverlapping(val.as_ptr(), ptr, 16);
    }

    #[inline(always)]
    unsafe fn store_unaligned(ptr: *mut F16, val: Self::Vector) {
        core::ptr::copy_nonoverlapping(val.as_ptr(), ptr, 16);
    }

    #[inline(always)]
    unsafe fn add(a: Self::Vector, b: Self::Vector) -> Self::Vector {
        if f16c_fma_available() {
            // SAFETY: the probe confirms F16C and AVX is part of AVX2 support.
            return f16c::add(a, b);
        }
        core::array::from_fn(|i| a[i] + b[i])
    }

    #[inline(always)]
    unsafe fn mul(a: Self::Vector, b: Self::Vector) -> Self::Vector {
        if f16c_fma_available() {
            // SAFETY: the probe confirms F16C and AVX is part of AVX2 support.
            return f16c::mul(a, b);
        }
        core::array::from_fn(|i| a[i] * b[i])
    }

    #[inline(always)]
    unsafe fn sub(a: Self::Vector, b: Self::Vector) -> Self::Vector {
        if f16c_fma_available() {
            // SAFETY: the probe confirms F16C and AVX is part of AVX2 support.
            return f16c::sub(a, b);
        }
        core::array::from_fn(|i| a[i] - b[i])
    }

    #[inline(always)]
    unsafe fn fmadd(a: Self::Vector, b: Self::Vector, c: Self::Vector) -> Self::Vector {
        if f16c_fma_available() {
            // SAFETY: the probe confirms F16C and FMA; AVX is part of AVX2 support.
            return f16c::fmadd(a, b, c);
        }
        core::array::from_fn(|i| a[i].scalar_fmadd(b[i], c[i]))
    }

    #[inline(always)]
    unsafe fn sum_reduce(v: Self::Vector) -> F16 {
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
        for i in 0..16 {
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
        let kept: [F16; 16] = core::array::from_fn(|i| if mask[i] { v[i] } else { F16::ZERO });
        sum_tree(&kept)
    }

    #[inline(always)]
    unsafe fn compress(src: Self::Vector, mask: Self::Mask) -> Self::Vector {
        let mut out = [F16::ZERO; 16];
        let mut k = 0;
        for i in 0..16 {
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
        for i in 0..16 {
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
        debug_assert_eq!(bits.len(), 16);
        core::array::from_fn(|i| bits[i])
    }

    #[inline(always)]
    unsafe fn leading_k_mask(k: usize) -> Self::Mask {
        core::array::from_fn(|i| i < k)
    }

    #[inline(always)]
    unsafe fn zero() -> Self::Vector {
        [F16::ZERO; 16]
    }

    #[inline(always)]
    unsafe fn splat(val: F16) -> Self::Vector {
        [val; 16]
    }

    #[inline(always)]
    unsafe fn mask_to_bitmask(mask: Self::Mask) -> u64 {
        let mut m = 0u64;
        for i in 0..16 {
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

    /// Adversarial 16-lane operand pair: subnormals, zero/negative-zero,
    /// max-normal (overflow candidates), min-subnormal (underflow candidates),
    /// round-to-even tie candidates, and mixed signs.
    fn operands() -> ([F16; 16], [F16; 16]) {
        let bits_a: [u16; 16] = [
            0x0000, 0x8000, 0x0001, 0x03FF, 0x0400, 0x7BFF, 0xFBFF, 0x3C00, 0x3C01, 0x4248, 0xC248,
            0x0002, 0x7800, 0xF800, 0x1000, 0x5640,
        ];
        let bits_b: [u16; 16] = [
            0x3C00, 0x3C00, 0x0001, 0x0002, 0x7BFF, 0x7BFF, 0x3800, 0x3C01, 0x3C01, 0x4248, 0x4248,
            0x03FF, 0x7800, 0x3400, 0x9000, 0xD640,
        ];
        (bits_a.map(F16::from_bits), bits_b.map(F16::from_bits))
    }

    /// `fmadd` operands. Lanes 0–4 are the ties where an f32 FMA followed by
    /// a narrowing conversion disagrees with one binary16 rounding, or the
    /// exact tie next to that case. The remaining lanes keep `c = b`.
    fn fmadd_operands() -> ([F16; 16], [F16; 16], [F16; 16]) {
        let (mut a, mut b) = operands();
        let mut c = b;
        // 40 * 60.625 + 2^-14 = 2425 + 2^-14 → 2426. The f32 path returns 2424.
        a[0] = F16::from_bits(0x5100);
        b[0] = F16::from_bits(0x5394);
        c[0] = F16::from_bits(0x0400);
        // Same product, zero addend: the exact tie 2425 rounds to even (2424).
        a[1] = F16::from_bits(0x5100);
        b[1] = F16::from_bits(0x5394);
        c[1] = F16::from_bits(0x0000);
        // Negative image of lane 0.
        a[2] = F16::from_bits(0xD100);
        b[2] = F16::from_bits(0x5394);
        c[2] = F16::from_bits(0x8400);
        // Below-tie residual: single rounding is 0x3E01, the f32 path is 0x3E02.
        a[3] = F16::from_bits(0x3E00);
        b[3] = F16::from_bits(0x3C01);
        c[3] = F16::from_bits(0x8001);
        // Subnormal addend under a normal product.
        a[4] = F16::from_bits(0x3C10);
        b[4] = F16::from_bits(0x3C20);
        c[4] = F16::from_bits(0x0001);
        (a, b, c)
    }

    /// The F16C hardware arithmetic must be bitwise-equal to Eunomia's single
    /// binary16 rounding on every finite pattern, including subnormals,
    /// overflow to infinity, and the fused ties above. Skips the hardware
    /// compare (with a notice) only on a host without F16C; the witness bits
    /// are checked through the kernel either way, so the software fallback is
    /// held to the same rounding.
    #[test]
    fn f16c_arithmetic_matches_software_bitwise() {
        let (a, b) = operands();
        let (fa, fb, fc) = fmadd_operands();
        // SAFETY: `Avx2::fmadd` probes F16C and uses `scalar_fmadd` when the
        // extension is absent. The operands are plain values.
        let fma = unsafe { <Avx2 as BackendKernel<F16>>::fmadd(fa, fb, fc) };
        assert_eq!(fma[0].to_bits(), 0x68BD, "fmadd(40, 60.625, 2^-14)");
        assert_eq!(fma[1].to_bits(), 0x68BC, "exact tie rounds to even");
        assert_eq!(fma[2].to_bits(), 0xE8BD, "negative witness");
        assert_eq!(fma[3].to_bits(), 0x3E01, "below-tie residual");
        assert_eq!(fma[4].to_bits(), 0x3C31, "subnormal addend");
        let doubled = F16::from_f32(fa[0].to_f32().mul_add(fb[0].to_f32(), fc[0].to_f32()));
        assert_eq!(
            doubled.to_bits(),
            0x68BC,
            "fixture must show the double rounding"
        );
        assert_ne!(fma[0].to_bits(), doubled.to_bits());

        if !std::is_x86_feature_detected!("f16c") || !std::is_x86_feature_detected!("fma") {
            eprintln!("skipping hardware compare: host lacks f16c/fma");
            return;
        }

        // SAFETY: f16c/fma confirmed above; array operands are plain values.
        let (hw_add, hw_sub, hw_mul, hw_fma) = unsafe {
            (
                <Avx2 as BackendKernel<F16>>::add(a, b),
                <Avx2 as BackendKernel<F16>>::sub(a, b),
                <Avx2 as BackendKernel<F16>>::mul(a, b),
                <Avx2 as BackendKernel<F16>>::fmadd(fa, fb, fc),
            )
        };

        for i in 0..16 {
            let sw_add = a[i] + b[i];
            let sw_sub = a[i] - b[i];
            let sw_mul = a[i] * b[i];
            let sw_fma = fa[i].scalar_fmadd(fb[i], fc[i]);
            assert_eq!(hw_add[i].to_bits(), sw_add.to_bits(), "add lane {i}");
            assert_eq!(hw_sub[i].to_bits(), sw_sub.to_bits(), "sub lane {i}");
            assert_eq!(hw_mul[i].to_bits(), sw_mul.to_bits(), "mul lane {i}");
            assert_eq!(hw_fma[i].to_bits(), sw_fma.to_bits(), "fmadd lane {i}");
        }

        // The witness has to be repaired in whichever lane it occupies. A
        // splat would hide an index that writes the repaired value into the
        // wrong lane. `fmadd(1, 1, 0)` on the other lanes is exact.
        for lane in 0..16 {
            let mut va = [F16::from_bits(0x3C00); 16];
            let mut vb = [F16::from_bits(0x3C00); 16];
            let mut vc = [F16::from_bits(0x0000); 16];
            va[lane] = F16::from_bits(0x5100);
            vb[lane] = F16::from_bits(0x5394);
            vc[lane] = F16::from_bits(0x0400);
            // SAFETY: f16c/fma confirmed above.
            let got = unsafe { <Avx2 as BackendKernel<F16>>::fmadd(va, vb, vc) };
            assert_eq!(got[lane].to_bits(), 0x68BD, "witness lane {lane}");
            for other in 0..16 {
                if other != lane {
                    assert_eq!(
                        got[other].to_bits(),
                        0x3C00,
                        "lane {other} while repairing {lane}"
                    );
                }
            }
        }

        // Cartesian product over a binade sample. The witness factors are in
        // the set, and so are subnormals, signed zeros, and the overflow ends.
        let samples: [u16; 12] = [
            0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x0400, 0x8400, 0x3C00, 0x3C01, 0x5100, 0x5394,
            0x7BFF,
        ];
        for &ab in &samples {
            for &bb in &samples {
                for &cb in &samples {
                    let va = [F16::from_bits(ab); 16];
                    let vb = [F16::from_bits(bb); 16];
                    let vc = [F16::from_bits(cb); 16];
                    // SAFETY: f16c/fma confirmed above.
                    let got = unsafe { <Avx2 as BackendKernel<F16>>::fmadd(va, vb, vc) };
                    let expect =
                        F16::from_bits(ab).scalar_fmadd(F16::from_bits(bb), F16::from_bits(cb));
                    assert_eq!(
                        got[0].to_bits(),
                        expect.to_bits(),
                        "fmadd({ab:#06x}, {bb:#06x}, {cb:#06x})"
                    );
                }
            }
        }
    }

    /// NaN operands must produce NaN (payload bits are the hardware quieting
    /// convention, deliberately not asserted — same contract as the native
    /// f32/f64 backends).
    #[test]
    fn f16c_arithmetic_propagates_nan() {
        if !std::is_x86_feature_detected!("f16c") || !std::is_x86_feature_detected!("fma") {
            eprintln!("skipping: host lacks f16c/fma");
            return;
        }
        let nan = F16::NAN;
        let a = [nan; 16];
        let b = [F16::from_f32(1.0); 16];
        // SAFETY: f16c/fma confirmed above.
        let out = unsafe { <Avx2 as BackendKernel<F16>>::add(a, b) };
        assert!(out.iter().all(|x| x.is_nan()), "NaN must propagate");
    }

    fn sequential_fold(v: &[F16; 16]) -> F16 {
        v.iter().copied().fold(F16::ZERO, |acc, x| acc + x)
    }

    /// `sum_reduce` follows the documented halving tree, not the
    /// sequential fold it replaced. The fixture discriminates: the
    /// tree cancels the ±4096 pair (lanes 0 and 8, paired at the first
    /// level) before the ones are summed (result 14), while a
    /// sequential fold absorbs seven ones into 4096 and the
    /// cancellation then discards them (result 7). This test executes
    /// on every host — the tree is the kernel's evaluation, with or
    /// without F16C.
    #[test]
    fn sum_reduce_follows_the_documented_tree_partition() {
        let mut v = [F16::from_f32(1.0); 16];
        v[0] = F16::from_f32(4096.0);
        v[8] = F16::from_f32(-4096.0);

        assert_eq!(
            sequential_fold(&v).to_bits(),
            F16::from_f32(7.0).to_bits(),
            "fixture must discriminate tree from sequential fold"
        );
        // SAFETY: array operand is a plain value.
        let got = unsafe { <Avx2 as BackendKernel<F16>>::sum_reduce(v) };
        assert_eq!(got.to_bits(), tree_expected(&v).to_bits());
        assert_eq!(got.to_bits(), F16::from_f32(14.0).to_bits());

        // A rounding-sensitive fixture: mixed magnitudes where the
        // association changes which intermediate roundings occur.
        let (w, _) = operands();
        // SAFETY: array operand is a plain value.
        let got = unsafe { <Avx2 as BackendKernel<F16>>::sum_reduce(w) };
        assert_eq!(got.to_bits(), tree_expected(&w).to_bits());
    }

    /// `masked_sum_reduce` is the same tree over the mask-zeroed vector.
    #[test]
    fn masked_sum_reduce_follows_the_documented_tree_partition() {
        let mut v = [F16::from_f32(1.0); 16];
        v[0] = F16::from_f32(4096.0);
        v[8] = F16::from_f32(-4096.0);
        let mut mask = [true; 16];
        mask[8] = false;

        let kept: [F16; 16] = core::array::from_fn(|i| if mask[i] { v[i] } else { F16::ZERO });
        // SAFETY: array operands are plain values.
        let got = unsafe { <Avx2 as BackendKernel<F16>>::masked_sum_reduce(v, mask) };
        assert_eq!(got.to_bits(), tree_expected(&kept).to_bits());
    }

    /// The partition in staged form, written directly from the module
    /// doc: `w_i = u_i + u_{i+2}` over `u_i = t_i + t_{i+4}` over
    /// `t_i = v_i + v_{i+8}`, summed as `w_0 + w_1`.
    fn tree_expected(v: &[F16; 16]) -> F16 {
        let t: [F16; 8] = core::array::from_fn(|i| v[i] + v[i + 8]);
        let u: [F16; 4] = core::array::from_fn(|i| t[i] + t[i + 4]);
        let w: [F16; 2] = core::array::from_fn(|i| u[i] + u[i + 2]);
        w[0] + w[1]
    }
}
