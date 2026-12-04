use eunomia::{
    unsafe_intrinsics::{avx2, avx512},
    Bf16, Bf4, Bf8, F32, F4,
};

use super::unpack_int4_tail;

#[cfg(all(test, feature = "std"))]
mod tests;

pub(super) const INT4_BLOCK: usize = 32;

#[inline(always)]
pub(super) fn has_avx2() -> bool {
    #[cfg(feature = "std")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "avx2")
    }
}

#[inline(always)]
fn has_avx512<const BW: bool>() -> bool {
    #[cfg(feature = "std")]
    {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512vl")
            && (!BW || std::is_x86_feature_detected!("avx512bw"))
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(all(target_feature = "avx512f", target_feature = "avx512vl"))
            && (!BW || cfg!(target_feature = "avx512bw"))
    }
}

// The provider kernels bound their accesses by the shorter of the input and
// output slices (with two outputs per byte for paired formats).
#[inline(always)]
fn dispatch<const BW: bool, S, D>(
    packed: &[S],
    unpacked: &mut [D],
    wide: unsafe fn(&[S], &mut [D]),
    narrow: unsafe fn(&[S], &mut [D]),
    portable: impl FnOnce(&[S], &mut [D]),
) {
    if has_avx512::<BW>() {
        // SAFETY: the probe checks every feature required by the selected kernel.
        unsafe { wide(packed, unpacked) };
    } else if has_avx2() {
        // SAFETY: the narrow kernels require only AVX2.
        unsafe { narrow(packed, unpacked) };
    } else {
        portable(packed, unpacked);
    }
}

#[inline]
fn unpack_items<S: Copy, D>(packed: &[S], unpacked: &mut [D], decode: impl Fn(S) -> D) {
    for (&input, output) in packed.iter().zip(unpacked) {
        *output = decode(input);
    }
}

#[inline]
fn unpack_pairs<D: Copy>(packed: &[u8], unpacked: &mut [D], decode: impl Fn(u8) -> [D; 2]) {
    for (&input, output) in packed.iter().zip(unpacked.chunks_exact_mut(2)) {
        output.copy_from_slice(&decode(input));
    }
}

#[inline]
fn narrow_exactly(value: f32) -> Bf16 {
    // The provider widens Bf4/Bf8 exactly and the resulting bits fit in
    // Bf16. Taking the high word preserves signed zeros and NaN payloads.
    let [_, _, low, high] = value.to_bits().to_le_bytes();
    Bf16::from_bits(u16::from_le_bytes([low, high]))
}

/// Unpacks Bf8 elements to Bf16 for accumulation.
#[inline]
pub fn unpack_bf8_to_bf16(packed: &[Bf8], unpacked: &mut [Bf16]) {
    dispatch::<true, _, _>(
        packed,
        unpacked,
        avx512::unpack_bf8_to_bf16,
        avx2::unpack_bf8_to_bf16,
        |input, output| unpack_items(input, output, |value| narrow_exactly(value.to_f32())),
    );
}

/// Unpacks Bf4 elements to Bf16 for accumulation.
#[inline]
pub fn unpack_bf4_to_bf16(packed: &[Bf4], unpacked: &mut [Bf16]) {
    dispatch::<true, _, _>(
        packed,
        unpacked,
        avx512::unpack_bf4_to_bf16,
        avx2::unpack_bf4_to_bf16,
        |input, output| unpack_items(input, output, |value| narrow_exactly(value.to_f32())),
    );
}

/// Unpacks two Bf4 values per byte to Bf16, low nibble first.
#[inline]
pub fn unpack_packed_bf4_to_bf16(packed: &[u8], unpacked: &mut [Bf16]) {
    dispatch::<true, _, _>(
        packed,
        unpacked,
        avx512::unpack_bf4_to_bf16_packed,
        avx2::unpack_bf4_to_bf16_packed,
        |input, output| {
            unpack_pairs(input, output, |byte| {
                let (lo, hi) = Bf4::unpack_pair(byte);
                [narrow_exactly(lo.to_f32()), narrow_exactly(hi.to_f32())]
            });
        },
    );
}

/// Unpacks two F4 values per byte to F32, low nibble first.
#[inline]
pub fn unpack_packed_f4_to_f32(packed: &[u8], unpacked: &mut [F32]) {
    dispatch::<false, _, _>(
        packed,
        unpacked,
        avx512::unpack_f4_to_f32_packed,
        avx2::unpack_f4_to_f32_packed,
        |input, output| {
            unpack_pairs(input, output, |byte| {
                let (lo, hi) = F4::unpack_pair(byte);
                [F32(lo.to_f32()), F32(hi.to_f32())]
            });
        },
    );
}

/// AVX2 optimized int4 unpacker.
///
/// # Safety
/// The target CPU must support AVX2, and `unpacked.len()` must be at least
/// twice `packed.len()`. The safe `unpack_int4` entry point checks both.
#[target_feature(enable = "avx2")]
pub unsafe fn unpack_int4_avx2(packed: &[u8], unpacked: &mut [i8]) {
    use core::arch::x86_64::{
        _mm256_and_si256, _mm256_loadu_si256, _mm256_permute2x128_si256, _mm256_set1_epi8,
        _mm256_setr_epi8, _mm256_shuffle_epi8, _mm256_srli_epi16, _mm256_storeu_si256,
        _mm256_unpackhi_epi8, _mm256_unpacklo_epi8,
    };

    let len = packed.len();
    let mut i = 0;

    let mask = _mm256_set1_epi8(0x0F);
    let lookup = _mm256_setr_epi8(
        0, 1, 2, 3, 4, 5, 6, 7, -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, -8, -7, -6,
        -5, -4, -3, -2, -1,
    );

    while i + INT4_BLOCK <= len {
        let v = _mm256_loadu_si256(packed.as_ptr().add(i).cast());

        let low_nibbles = _mm256_and_si256(v, mask);
        let high_nibbles = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask);

        let low_signed = _mm256_shuffle_epi8(lookup, low_nibbles);
        let high_signed = _mm256_shuffle_epi8(lookup, high_nibbles);

        let res_lo = _mm256_unpacklo_epi8(low_signed, high_signed);
        let res_hi = _mm256_unpackhi_epi8(low_signed, high_signed);

        let res0 = _mm256_permute2x128_si256(res_lo, res_hi, 0x20);
        let res1 = _mm256_permute2x128_si256(res_lo, res_hi, 0x31);

        _mm256_storeu_si256(unpacked.as_mut_ptr().add(2 * i).cast(), res0);
        _mm256_storeu_si256(unpacked.as_mut_ptr().add(2 * i + 32).cast(), res1);

        i += INT4_BLOCK;
    }

    unpack_int4_tail(&packed[i..], &mut unpacked[2 * i..]);
}
