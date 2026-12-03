#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m128i, __m256i, __m512i, _mm256_cvtepi8_epi16, _mm256_cvtepi8_epi32, _mm256_loadu_si256,
    _mm256_storeu_si256, _mm512_cvtepi8_epi16, _mm512_cvtepi8_epi32, _mm512_storeu_si512,
    _mm_loadl_epi64, _mm_loadu_si128,
};

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::{
    vget_high_s16, vget_high_s8, vget_low_s16, vget_low_s8, vld1_s8, vld1q_s8, vmovl_s16, vmovl_s8,
    vst1q_s16, vst1q_s32,
};

pub use hermes_simd_intrinsics::unpack_int4;

/// Widens a slice of `i8` values to `i16` using sign-extension.
#[inline]
pub fn widen_i8_to_i16(src: &[i8], dest: &mut [i16]) {
    let len = src.len().min(dest.len());
    let mut i = 0;

    #[cfg(target_arch = "x86_64")]
    {
        // `_mm512_cvtepi8_epi16` (`vpmovsxbw`) is an AVX-512**BW** instruction, not
        // AVX-512F. `TargetId::Avx512` only detects `avx512f`, so gating on it
        // would `#UD` on an AVX-512F-without-BW part (e.g. Knights Landing). Detect
        // `avx512bw` (which implies `avx512f` on every real CPU) directly.
        #[cfg(feature = "std")]
        let avx512bw = std::is_x86_feature_detected!("avx512bw");
        #[cfg(not(feature = "std"))]
        let avx512bw = cfg!(target_feature = "avx512bw");
        if avx512bw {
            while i + 32 <= len {
                unsafe {
                    #[expect(
                        clippy::cast_ptr_alignment,
                        reason = "_mm256_loadu_si256 accepts the deliberately unaligned source"
                    )]
                    let src_ptr = src.as_ptr().add(i).cast::<__m256i>();
                    let a = _mm256_loadu_si256(src_ptr);
                    let res = _mm512_cvtepi8_epi16(a);
                    #[expect(
                        clippy::cast_ptr_alignment,
                        reason = "_mm512_storeu_si512 accepts the deliberately unaligned output"
                    )]
                    let dest_ptr = dest.as_mut_ptr().add(i).cast::<__m512i>();
                    _mm512_storeu_si512(dest_ptr, res);
                }
                i += 32;
            }
        }
        if crate::target::TargetId::Avx2.is_supported() {
            while i + 16 <= len {
                unsafe {
                    let src_ptr = src.as_ptr().add(i);
                    #[expect(
                        clippy::cast_ptr_alignment,
                        reason = "_mm_loadu_si128 accepts the deliberately unaligned source"
                    )]
                    let a = _mm_loadu_si128(src_ptr.cast::<__m128i>());
                    let res = _mm256_cvtepi8_epi16(a);
                    #[expect(
                        clippy::cast_ptr_alignment,
                        reason = "_mm256_storeu_si256 accepts the deliberately unaligned output"
                    )]
                    let dest_ptr = dest.as_mut_ptr().add(i).cast::<__m256i>();
                    _mm256_storeu_si256(dest_ptr, res);
                }
                i += 16;
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        if crate::target::TargetId::Neon.is_supported() {
            while i + 16 <= len {
                unsafe {
                    let src_ptr = src.as_ptr().add(i);
                    let a = vld1q_s8(src_ptr);
                    let low = vget_low_s8(a);
                    let high = vget_high_s8(a);
                    let res_low = vmovl_s8(low);
                    let res_high = vmovl_s8(high);
                    let dest_ptr = dest.as_mut_ptr().add(i);
                    vst1q_s16(dest_ptr, res_low);
                    vst1q_s16(dest_ptr.add(8), res_high);
                }
                i += 16;
            }
        }
    }

    while i < len {
        dest[i] = i16::from(src[i]);
        i += 1;
    }
}

/// Widens a slice of `i8` values to `i32` using sign-extension.
#[inline]
pub fn widen_i8_to_i32(src: &[i8], dest: &mut [i32]) {
    let len = src.len().min(dest.len());
    let mut i = 0;

    #[cfg(target_arch = "x86_64")]
    {
        if crate::target::TargetId::Avx512.is_supported() {
            while i + 16 <= len {
                unsafe {
                    let src_ptr = src.as_ptr().add(i);
                    #[expect(
                        clippy::cast_ptr_alignment,
                        reason = "_mm_loadu_si128 accepts the deliberately unaligned source"
                    )]
                    let a = _mm_loadu_si128(src_ptr.cast::<__m128i>());
                    let res = _mm512_cvtepi8_epi32(a);
                    #[expect(
                        clippy::cast_ptr_alignment,
                        reason = "_mm512_storeu_si512 accepts the deliberately unaligned output"
                    )]
                    let dest_ptr = dest.as_mut_ptr().add(i).cast::<__m512i>();
                    _mm512_storeu_si512(dest_ptr, res);
                }
                i += 16;
            }
        }
        if crate::target::TargetId::Avx2.is_supported() {
            while i + 8 <= len {
                unsafe {
                    let src_ptr = src.as_ptr().add(i);
                    #[expect(
                        clippy::cast_ptr_alignment,
                        reason = "_mm_loadl_epi64 accepts the deliberately unaligned source"
                    )]
                    let a = _mm_loadl_epi64(src_ptr.cast::<__m128i>());
                    let res = _mm256_cvtepi8_epi32(a);
                    #[expect(
                        clippy::cast_ptr_alignment,
                        reason = "_mm256_storeu_si256 accepts the deliberately unaligned output"
                    )]
                    let dest_ptr = dest.as_mut_ptr().add(i).cast::<__m256i>();
                    _mm256_storeu_si256(dest_ptr, res);
                }
                i += 8;
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        if crate::target::TargetId::Neon.is_supported() {
            while i + 8 <= len {
                unsafe {
                    let src_ptr = src.as_ptr().add(i);
                    let a = vld1_s8(src_ptr);
                    let mid = vmovl_s8(a);
                    let low = vget_low_s16(mid);
                    let high = vget_high_s16(mid);
                    let res_low = vmovl_s16(low);
                    let res_high = vmovl_s16(high);
                    let dest_ptr = dest.as_mut_ptr().add(i);
                    vst1q_s32(dest_ptr, res_low);
                    vst1q_s32(dest_ptr.add(4), res_high);
                }
                i += 8;
            }
        }
    }

    while i < len {
        dest[i] = i32::from(src[i]);
        i += 1;
    }
}

/// Widens a slice of `crate::I8` wrapper values to `crate::I16` using sign-extension.
#[inline]
#[expect(
    non_snake_case,
    reason = "Public wrappers preserve the numeric domain type spelling"
)]
pub fn widen_I8_to_I16(src: &[crate::I8], dest: &mut [crate::I16]) {
    unsafe {
        let src_cast = core::slice::from_raw_parts(src.as_ptr().cast::<i8>(), src.len());
        let dest_cast =
            core::slice::from_raw_parts_mut(dest.as_mut_ptr().cast::<i16>(), dest.len());
        widen_i8_to_i16(src_cast, dest_cast);
    }
}

/// Widens a slice of `crate::I8` wrapper values to `crate::I32` using sign-extension.
#[inline]
#[expect(
    non_snake_case,
    reason = "Public wrappers preserve the numeric domain type spelling"
)]
pub fn widen_I8_to_I32(src: &[crate::I8], dest: &mut [crate::I32]) {
    unsafe {
        let src_cast = core::slice::from_raw_parts(src.as_ptr().cast::<i8>(), src.len());
        let dest_cast =
            core::slice::from_raw_parts_mut(dest.as_mut_ptr().cast::<i32>(), dest.len());
        widen_i8_to_i32(src_cast, dest_cast);
    }
}
