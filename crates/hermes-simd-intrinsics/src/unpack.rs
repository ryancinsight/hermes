//! Packed integer decoding shared by the facade and the native backends.

#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "x86_64")]
pub(crate) mod x86_64;

/// Expands each byte into two signed INT4 values, low nibble first.
///
/// Writes exactly two values per input byte. Any remaining destination
/// entries retain their original value.
///
/// # Panics
///
/// Panics before writing if the destination cannot hold the decoded input.
#[inline]
pub fn unpack_int4(packed: &[u8], unpacked: &mut [i8]) {
    assert!(packed.len() <= unpacked.len() / 2);

    #[cfg(target_arch = "x86_64")]
    if packed.len() >= x86_64::INT4_BLOCK && x86_64::has_avx2() {
        // SAFETY: the probe establishes the ISA and the preflight establishes
        // the destination capacity.
        unsafe { x86_64::unpack_int4_avx2(packed, unpacked) };
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: the preflight establishes capacity for all decoded bytes.
        unsafe { neon::unpack_int4(packed, unpacked) };
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        unpack_int4_tail(packed, unpacked);
    }
}

#[inline]
fn unpack_int4_tail(packed: &[u8], unpacked: &mut [i8]) {
    for (&byte, pair) in packed.iter().zip(unpacked.chunks_exact_mut(2)) {
        let byte = byte.cast_signed();
        pair[0] = (byte << 4) >> 4;
        pair[1] = byte >> 4;
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    #[test]
    fn int4_matches_scalar_across_unaligned_block_boundaries() {
        let bytes = core::array::from_fn::<_, 257, _>(|i| {
            u8::try_from(i.saturating_sub(1))
                .expect("invariant: the fixture covers all byte values")
        });
        for n in [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 256] {
            let packed = &bytes[1..][..n];
            let mut expected = [99; 515];
            let mut actual = expected;
            unpack_int4_tail(packed, &mut expected[1..]);
            unpack_int4(packed, &mut actual[1..]);
            assert_eq!(actual, expected, "{n} packed bytes");
        }
    }

    #[test]
    fn int4_rejects_short_destinations_before_writing() {
        let mut output = [42; 3];
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            unpack_int4(&[0x78, 0x96], &mut output);
        }));
        let payload = result.expect_err("a short destination must panic");
        let message = payload
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
            .unwrap_or_default();
        assert!(
            message.contains("packed.len() <= unpacked.len() / 2"),
            "the capacity preflight must reject the call: {message:?}"
        );
        assert_eq!(output, [42; 3]);
    }
}
