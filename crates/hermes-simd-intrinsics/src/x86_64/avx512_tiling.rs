//! AVX-512 specific implementations of `TileMatrixMultiply` for `x86_64`.

#![cfg(target_arch = "x86_64")]

use crate::Avx512;
use core::arch::x86_64::{
    _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_set1_ps, _mm512_setzero_ps, _mm512_storeu_ps,
};
use eunomia::{Bf16, F32, I32, I8};
use hermes_simd_core::view::TileMatrixMultiply;

// ---------------------------------------------------------------------------
// AVX-512 Implementations
// ---------------------------------------------------------------------------

/// Native AVX-512 BF16 dot-product tile implementation.
///
/// The two BF16 operands are loaded as 512-bit integer vectors and reinterpreted
/// as `__m512bh`; `DPBF16PS` consumes one BF16 pair per f32 accumulator lane.
/// The `K = 32` tile therefore emits 16 dot-product instructions per output row.
#[cfg(any(feature = "std", target_feature = "avx512bf16"))]
#[target_feature(enable = "avx512f,avx512bf16")]
unsafe fn tile_matmul_bf16_native(
    c: *mut F32,
    c_stride: usize,
    a: *const Bf16,
    a_stride: usize,
    b: *const Bf16,
    b_stride: usize,
) {
    use core::arch::x86_64::{
        __m512bh, __m512i, _mm512_dpbf16_ps, _mm512_loadu_ps, _mm512_loadu_si512,
        _mm512_setzero_ps, _mm512_storeu_ps,
    };

    let mut c_regs = [_mm512_setzero_ps(); 16];
    for (row, accumulator) in c_regs.iter_mut().enumerate() {
        *accumulator = _mm512_loadu_ps(c.add(row * c_stride).cast::<f32>());
    }

    for k in (0..32).step_by(2) {
        // DPBF16PS consumes adjacent BF16 pairs for each f32 lane. Interleave
        // the two depth rows so lane `column` receives b[k,column] and
        // b[k+1,column].
        let mut b_values = [0u16; 32];
        for column in 0..16 {
            b_values[2 * column] = (*b.add(k * b_stride + column)).to_bits();
            b_values[2 * column + 1] = (*b.add((k + 1) * b_stride + column)).to_bits();
        }
        let b_vec =
            core::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(b_values.as_ptr().cast()));

        for (row, accumulator) in c_regs.iter_mut().enumerate() {
            let a0 = (*a.add(row * a_stride + k)).to_bits();
            let a1 = (*a.add(row * a_stride + k + 1)).to_bits();
            let mut a_values = [0u16; 32];
            for pair in a_values.chunks_exact_mut(2) {
                pair[0] = a0;
                pair[1] = a1;
            }
            let a_vec = core::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(
                a_values.as_ptr().cast(),
            ));
            *accumulator = _mm512_dpbf16_ps(*accumulator, a_vec, b_vec);
        }
    }

    for (row, accumulator) in c_regs.iter().enumerate() {
        _mm512_storeu_ps(c.add(row * c_stride).cast::<f32>(), *accumulator);
    }
}

impl TileMatrixMultiply<Bf16, Bf16, F32, Avx512, Avx512, 16, 16, 32> for Avx512 {
    // SAFETY: the dispatch site selects this native helper only after the exact
    // `avx512bf16` probe, or the conversion helper after `avx512f,bw,vl`. All
    // pointers address a complete 16x16x32 tile at the supplied strides.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    unsafe fn tile_matmul(
        c: *mut F32,
        c_stride: usize,
        a: *const Bf16,
        a_stride: usize,
        b: *const Bf16,
        b_stride: usize,
    ) {
        #[cfg(feature = "std")]
        if crate::has_avx512_bf16() {
            // SAFETY: the runtime probe above enables the exact instruction
            // set required by the native helper; tile pointers satisfy this
            // trait's complete-tile precondition.
            tile_matmul_bf16_native(c, c_stride, a, a_stride, b, b_stride);
            return;
        }
        #[cfg(all(not(feature = "std"), target_feature = "avx512bf16"))]
        {
            // SAFETY: this no-std build statically enables the helper's ISA.
            tile_matmul_bf16_native(c, c_stride, a, a_stride, b, b_stride);
            return;
        }

        let mut c_regs = [_mm512_setzero_ps(); 16];
        for i in 0..16 {
            c_regs[i] = _mm512_loadu_ps(c.add(i * c_stride) as *const f32);
        }

        for k in 0..32 {
            let mut a_vals = [0f32; 16];
            for i in 0..16 {
                a_vals[i] = eunomia::FloatElement::to_f32(*a.add(i * a_stride + k));
            }

            let b_ptr = b.add(k * b_stride);
            let mut b_vals = [0f32; 16];
            for j in 0..16 {
                b_vals[j] = eunomia::FloatElement::to_f32(*b_ptr.add(j));
            }
            let b_vec = _mm512_loadu_ps(b_vals.as_ptr());

            for i in 0..16 {
                let a_vec = _mm512_set1_ps(a_vals[i]);
                c_regs[i] = _mm512_fmadd_ps(a_vec, b_vec, c_regs[i]);
            }
        }

        for i in 0..16 {
            _mm512_storeu_ps(c.add(i * c_stride).cast::<f32>(), c_regs[i]);
        }
    }
}

/// Computes one signed `i8` 16×16×64 tile with AVX-512 VNNI.
///
/// AVX-512 VNNI provides `VPDPBUSD` (unsigned bytes × signed bytes), not the
/// signed-byte ZMM `VPDPBSSD` form. Biasing A by 128 makes it unsigned, then
/// subtracting `128 * sum(B[:, j])` from every output row recovers the exact
/// signed product in wrapping `i32` arithmetic.
///
/// # Safety
/// The CPU must support `avx512f` and `avx512vnni`. The pointers must address a
/// complete 16×16×64 tile at the supplied strides.
#[target_feature(enable = "avx512f,avx512vnni")]
unsafe fn tile_matmul_i8(
    c: *mut i32,
    c_stride: usize,
    a: *const i8,
    a_stride: usize,
    b: *const i8,
    b_stride: usize,
) {
    use core::arch::x86_64::{
        __m128i, __m512i, _mm512_castsi128_si512, _mm512_dpbusd_epi32, _mm512_inserti32x4,
        _mm512_loadu_si512, _mm512_set1_epi32, _mm512_set1_epi8, _mm512_setzero_si512,
        _mm512_storeu_si512, _mm512_sub_epi32, _mm512_xor_si512, _mm_loadu_si128,
        _mm_unpackhi_epi16, _mm_unpackhi_epi8, _mm_unpacklo_epi16, _mm_unpacklo_epi8,
    };

    let mut c_regs = [_mm512_setzero_si512(); 16];
    for (row, accumulator) in c_regs.iter_mut().enumerate() {
        #[expect(
            clippy::cast_ptr_alignment,
            reason = "_mm512_loadu_si512 accepts the deliberately unaligned tile row"
        )]
        let c_row = c.add(row * c_stride).cast::<__m512i>();
        *accumulator = _mm512_loadu_si512(c_row);
    }

    let byte_bias = _mm512_set1_epi8(i8::MIN);
    let mut bias_accumulator = _mm512_setzero_si512();
    for k in (0..64).step_by(4) {
        #[expect(
            clippy::cast_ptr_alignment,
            reason = "_mm_loadu_si128 accepts the deliberately unaligned tile row"
        )]
        let row0 = _mm_loadu_si128(b.add(k * b_stride).cast::<__m128i>());
        #[expect(
            clippy::cast_ptr_alignment,
            reason = "_mm_loadu_si128 accepts the deliberately unaligned tile row"
        )]
        let row1 = _mm_loadu_si128(b.add((k + 1) * b_stride).cast::<__m128i>());
        #[expect(
            clippy::cast_ptr_alignment,
            reason = "_mm_loadu_si128 accepts the deliberately unaligned tile row"
        )]
        let row2 = _mm_loadu_si128(b.add((k + 2) * b_stride).cast::<__m128i>());
        #[expect(
            clippy::cast_ptr_alignment,
            reason = "_mm_loadu_si128 accepts the deliberately unaligned tile row"
        )]
        let row3 = _mm_loadu_si128(b.add((k + 3) * b_stride).cast::<__m128i>());

        let unpack_lo_01 = _mm_unpacklo_epi8(row0, row1);
        let unpack_hi_01 = _mm_unpackhi_epi8(row0, row1);
        let unpack_lo_23 = _mm_unpacklo_epi8(row2, row3);
        let unpack_hi_23 = _mm_unpackhi_epi8(row2, row3);
        let packed_lo = _mm_unpacklo_epi16(unpack_lo_01, unpack_lo_23);
        let packed_mid_lo = _mm_unpackhi_epi16(unpack_lo_01, unpack_lo_23);
        let packed_mid_hi = _mm_unpacklo_epi16(unpack_hi_01, unpack_hi_23);
        let packed_hi = _mm_unpackhi_epi16(unpack_hi_01, unpack_hi_23);
        let b_vec = _mm512_inserti32x4(
            _mm512_inserti32x4(
                _mm512_inserti32x4(_mm512_castsi128_si512(packed_lo), packed_mid_lo, 1),
                packed_mid_hi,
                2,
            ),
            packed_hi,
            3,
        );

        bias_accumulator = _mm512_dpbusd_epi32(bias_accumulator, byte_bias, b_vec);
        for (row, accumulator) in c_regs.iter_mut().enumerate() {
            let a_val = core::ptr::read_unaligned(a.add(row * a_stride + k).cast::<i32>());
            let a_unsigned = _mm512_xor_si512(_mm512_set1_epi32(a_val), byte_bias);
            *accumulator = _mm512_dpbusd_epi32(*accumulator, a_unsigned, b_vec);
        }
    }

    for (row, accumulator) in c_regs.iter().enumerate() {
        let corrected = _mm512_sub_epi32(*accumulator, bias_accumulator);
        _mm512_storeu_si512(c.add(row * c_stride).cast(), corrected);
    }
}

impl TileMatrixMultiply<i8, i8, i32, Avx512, Avx512, 16, 16, 64> for Avx512 {
    #[target_feature(enable = "avx512f,avx512vnni")]
    unsafe fn tile_matmul(
        c: *mut i32,
        c_stride: usize,
        a: *const i8,
        a_stride: usize,
        b: *const i8,
        b_stride: usize,
    ) {
        tile_matmul_i8(c, c_stride, a, a_stride, b, b_stride);
    }
}

impl TileMatrixMultiply<I8, I8, I32, Avx512, Avx512, 16, 16, 64> for Avx512 {
    #[target_feature(enable = "avx512f,avx512vnni")]
    unsafe fn tile_matmul(
        c: *mut I32,
        c_stride: usize,
        a: *const I8,
        a_stride: usize,
        b: *const I8,
        b_stride: usize,
    ) {
        tile_matmul_i8(
            c.cast::<i32>(),
            c_stride,
            a.cast::<i8>(),
            a_stride,
            b.cast::<i8>(),
            b_stride,
        );
    }
}

pub use crate::unpack::x86_64::{
    unpack_bf4_to_bf16, unpack_bf8_to_bf16, unpack_int4_avx2, unpack_packed_bf4_to_bf16,
    unpack_packed_f4_to_f32,
};
pub use crate::unpack_int4;

#[cfg(test)]
mod int8_tests {
    use super::*;
    use alloc::vec::Vec;

    #[test]
    fn signed_tile_matches_wrapping_scalar_bitwise() {
        const M: usize = 16;
        const N: usize = 16;
        const K: usize = 64;

        if !std::is_x86_feature_detected!("avx512f") || !std::is_x86_feature_detected!("avx512vnni")
        {
            return;
        }

        let a: Vec<i8> = (0..M * K)
            .map(|index| ((index * 89 + 3) % 256) as u8 as i8)
            .collect();
        let b: Vec<i8> = (0..K * N)
            .map(|index| ((index * 41 + 128) % 256) as u8 as i8)
            .collect();
        let initial: Vec<i32> = (0..M * N)
            .map(|index| (index as i32).wrapping_mul(7_919).wrapping_sub(40_000))
            .collect();
        let mut expected = initial.clone();
        for row in 0..M {
            for column in 0..N {
                let mut sum = 0i32;
                for depth in 0..K {
                    sum = sum.wrapping_add(
                        i32::from(a[row * K + depth]) * i32::from(b[depth * N + column]),
                    );
                }
                expected[row * N + column] = expected[row * N + column].wrapping_add(sum);
            }
        }

        let mut primitive = initial.clone();
        unsafe {
            <Avx512 as TileMatrixMultiply<i8, i8, i32, Avx512, Avx512, M, N, K>>::tile_matmul(
                primitive.as_mut_ptr(),
                N,
                a.as_ptr(),
                K,
                b.as_ptr(),
                N,
            );
        }
        assert_eq!(primitive, expected);

        let wrapped_a: Vec<I8> = a.iter().copied().map(I8).collect();
        let wrapped_b: Vec<I8> = b.iter().copied().map(I8).collect();
        let mut wrapped_c: Vec<I32> = initial.iter().copied().map(I32).collect();
        unsafe {
            <Avx512 as TileMatrixMultiply<I8, I8, I32, Avx512, Avx512, M, N, K>>::tile_matmul(
                wrapped_c.as_mut_ptr(),
                N,
                wrapped_a.as_ptr(),
                K,
                wrapped_b.as_ptr(),
                N,
            );
        }
        assert_eq!(
            wrapped_c
                .into_iter()
                .map(|value| value.0)
                .collect::<Vec<_>>(),
            expected
        );
    }
}
