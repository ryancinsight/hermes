use crate::x86_64::avx512_tiling::{
    unpack_bf4_to_bf16, unpack_bf8_to_bf16, unpack_packed_bf4_to_bf16, unpack_packed_f4_to_f32,
};
use eunomia::{Bf16, Bf4, Bf8, F32, F4};

const BYTES: [u8; 256] = {
    let mut bytes = [0; 256];
    let mut i = 1;
    while i < bytes.len() {
        bytes[i] = bytes[i - 1] + 1;
        i += 1;
    }
    bytes
};

fn verify<S, D: Copy, Bits: Eq + core::fmt::Debug, const WIDTH: usize>(
    input: &[S],
    sentinel: D,
    unpack: impl Fn(&[S], &mut [D]),
    expected: impl Fn(&S) -> [Bits; WIDTH],
    bits: impl Fn(D) -> Bits,
) {
    for (n, capacity) in [
        (0, 7),
        (1, 1),
        (17, 33),
        (33, 31),
        (33, 67),
        (255, 513),
        (255, 509),
    ] {
        let input = &input[1..][..n];
        let mut actual = [sentinel; 515];
        unpack(input, &mut actual[1..][..capacity]);
        let written = input.len().min(capacity / WIDTH) * WIDTH;
        let expected = core::iter::once(bits(sentinel))
            .chain(input.iter().take(written / WIDTH).flat_map(&expected))
            .chain(core::iter::repeat_with(|| bits(sentinel)));
        for (i, (value, expected)) in actual.into_iter().map(&bits).zip(expected).enumerate() {
            assert_eq!(value, expected, "n={n}, capacity={capacity}, slot={i}");
        }
    }
}

fn bf16_bits(value: f32) -> u16 {
    u16::try_from(value.to_bits() >> 16).expect("invariant: only the high word remains")
}

#[test]
fn unpacked_bf4_and_bf8_preserve_provider_bits() {
    let bf4 = BYTES.map(Bf4);
    let bf8 = BYTES.map(Bf8);
    let sentinel = Bf16::from_bits(0x7fff);
    verify(
        &bf4,
        sentinel,
        unpack_bf4_to_bf16,
        |v| [bf16_bits(v.to_f32())],
        Bf16::to_bits,
    );
    verify(
        &bf8,
        sentinel,
        unpack_bf8_to_bf16,
        |v| [bf16_bits(v.to_f32())],
        Bf16::to_bits,
    );
}

#[test]
fn packed_float_unpack_decodes_complete_pairs_and_keeps_the_tail() {
    verify(
        &BYTES,
        Bf16::from_bits(0x7fff),
        unpack_packed_bf4_to_bf16,
        |&byte| {
            [
                bf16_bits(Bf4(byte & 15).to_f32()),
                bf16_bits(Bf4(byte >> 4).to_f32()),
            ]
        },
        Bf16::to_bits,
    );
    verify(
        &BYTES,
        F32(37.0),
        unpack_packed_f4_to_f32,
        |&byte| {
            [
                F4(byte & 15).to_f32().to_bits(),
                F4(byte >> 4).to_f32().to_bits(),
            ]
        },
        |v| v.0.to_bits(),
    );
}
