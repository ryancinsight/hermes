use core::arch::aarch64::{
    vld1_s8, vld1q_s8, vshl_n_s8, vshlq_n_s8, vshr_n_s8, vshrq_n_s8, vst1_s8, vst1q_s8, vzip1q_s8,
    vzip2q_s8, vzip_s8,
};

use super::unpack_int4_tail;

/// # Safety
/// The destination must hold two elements per byte of input.
#[inline(always)]
pub(super) unsafe fn unpack_int4(packed: &[u8], unpacked: &mut [i8]) {
    let len = packed.len();
    let input = packed.as_ptr().cast::<i8>();
    let output = unpacked.as_mut_ptr();
    let mut i = 0;

    // SAFETY: AArch64 supports NEON. A complete input block and the caller's
    // capacity check cover both output vectors, including the 8-byte tail.
    unsafe {
        while i + 16 <= len {
            let bytes = vld1q_s8(input.add(i));
            let low = vshrq_n_s8(vshlq_n_s8(bytes, 4), 4);
            let high = vshrq_n_s8(bytes, 4);
            vst1q_s8(output.add(2 * i), vzip1q_s8(low, high));
            vst1q_s8(output.add(2 * i + 16), vzip2q_s8(low, high));
            i += 16;
        }
        if i + 8 <= len {
            let bytes = vld1_s8(input.add(i));
            let low = vshr_n_s8(vshl_n_s8(bytes, 4), 4);
            let high = vshr_n_s8(bytes, 4);
            let pair = vzip_s8(low, high);
            vst1_s8(output.add(2 * i), pair.0);
            vst1_s8(output.add(2 * i + 8), pair.1);
            i += 8;
        }
    }

    unpack_int4_tail(&packed[i..], &mut unpacked[2 * i..]);
}
