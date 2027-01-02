//! Regression tests for raw-byte popcount reductions (issue #404).

use hermes_simd::{
    reduce_popcount, reduce_popcount_and, reduce_popcount_or, reduce_popcount_xor, Bf16, F16, I16,
    I8,
};
use hermes_simd_core::align::Unaligned;
use hermes_simd_core::execution::Unmasked;
use hermes_simd_core::view::{SimdError, SimdView};
use hermes_simd_intrinsics::Scalar;

fn expected_i8_all(a: &[i8], b: &[i8]) -> (usize, usize, usize, usize) {
    let single = a.iter().map(|&x| x.count_ones() as usize).sum();
    let and = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| (x & y).count_ones() as usize)
        .sum();
    let or = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| (x | y).count_ones() as usize)
        .sum();
    let xor = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| (x ^ y).count_ones() as usize)
        .sum();
    (single, and, or, xor)
}

#[test]
fn issue_404_witness_values_all_entry_points() {
    // i8 witnesses
    assert_eq!(reduce_popcount(&vec![1_i8; 200]), 200);
    assert_eq!(reduce_popcount(&vec![-1_i8; 16]), 128);
    assert_eq!(
        reduce_popcount_xor(&vec![0x0F_i8; 40], &vec![0_i8; 40]).unwrap(),
        160
    );
    assert_eq!(
        reduce_popcount_and(&vec![0x0F_i8; 40], &vec![-1_i8; 40]).unwrap(),
        160
    );
    assert_eq!(
        reduce_popcount_or(&vec![0x0F_i8; 40], &vec![-0x10_i8; 40]).unwrap(),
        320
    );

    // Eunomia I8 witnesses
    let i8_neg = vec![I8(-1); 64];
    let i8_200 = vec![I8(-1); 200];
    assert_eq!(reduce_popcount(&i8_neg), 512);
    assert_eq!(reduce_popcount(&i8_200), 1600);
    assert_eq!(
        reduce_popcount_and(&i8_neg, &vec![I8(0x55); 64]).unwrap(),
        256
    );
    assert_eq!(reduce_popcount_or(&i8_neg, &vec![I8(0); 64]).unwrap(), 512);
    assert_eq!(
        reduce_popcount_xor(&i8_neg, &vec![I8(0x55); 64]).unwrap(),
        256
    );

    // i16 & Eunomia I16 witnesses
    assert_eq!(reduce_popcount(&vec![-1_i16; 1024]), 16_384);
    assert_eq!(reduce_popcount(&vec![-1_i16; 2048]), 32_768);
    assert_eq!(reduce_popcount(&vec![-1_i16; 4096]), 65_536);
    let i16_4096 = vec![I16(-1); 4096];
    let i16_zero = vec![I16(0); 4096];
    assert_eq!(reduce_popcount(&i16_4096), 65_536);
    assert_eq!(reduce_popcount_and(&i16_4096, &i16_4096).unwrap(), 65_536);
    assert_eq!(reduce_popcount_or(&i16_4096, &i16_zero).unwrap(), 65_536);
    assert_eq!(reduce_popcount_xor(&i16_4096, &i16_zero).unwrap(), 65_536);

    // F16 witnesses (0x7BFF has 14 set bits)
    let f16_4096 = vec![F16::from_bits(0x7BFF); 4096];
    let f16_8192 = vec![F16::from_bits(0x7BFF); 8192];
    assert_eq!(reduce_popcount(&f16_4096), 4096 * 14);
    assert_eq!(reduce_popcount(&f16_8192), 8192 * 14);
    assert_eq!(
        reduce_popcount_xor(&f16_8192, &vec![F16::from_bits(0); 8192]).unwrap(),
        8192 * 14
    );
    assert_eq!(
        reduce_popcount_and(&f16_8192, &f16_8192).unwrap(),
        8192 * 14
    );
    assert_eq!(
        reduce_popcount_or(&f16_8192, &vec![F16::from_bits(0); 8192]).unwrap(),
        8192 * 14
    );

    // Bf16 witnesses (0x3F80 has 7 set bits)
    let bf16_101 = vec![Bf16::from_bits(0x3F80); 101];
    let bf16_1000 = vec![Bf16::from_bits(0x3F80); 1000];
    assert_eq!(reduce_popcount(&bf16_101), 707);
    assert_eq!(reduce_popcount(&bf16_1000), 7000);
    assert_eq!(
        reduce_popcount_xor(&bf16_1000, &vec![Bf16::from_bits(0); 1000]).unwrap(),
        7000
    );
    assert_eq!(reduce_popcount_and(&bf16_1000, &bf16_1000).unwrap(), 7000);
    assert_eq!(
        reduce_popcount_or(&bf16_1000, &vec![Bf16::from_bits(0); 1000]).unwrap(),
        7000
    );
}

#[test]
fn issue_404_byte_boundary_tails_and_batch_flush() {
    let lengths = [
        0usize, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 895, 896,
        897, 1025, 64_000, 64_065,
    ];
    for &len in &lengths {
        let a: Vec<i8> = (0..len)
            .map(|i| ((i.wrapping_mul(73).wrapping_add(19)) & 0xFF) as i8)
            .collect();
        let b: Vec<i8> = (0..len)
            .map(|i| ((i.wrapping_mul(41).wrapping_add(7)) & 0xFF) as i8)
            .collect();
        let (exp_s, exp_a, exp_o, exp_x) = expected_i8_all(&a, &b);

        assert_eq!(reduce_popcount(&a), exp_s, "dispatch single len={len}");
        assert_eq!(
            reduce_popcount_and(&a, &b).unwrap(),
            exp_a,
            "dispatch and len={len}"
        );
        assert_eq!(
            reduce_popcount_or(&a, &b).unwrap(),
            exp_o,
            "dispatch or len={len}"
        );
        assert_eq!(
            reduce_popcount_xor(&a, &b).unwrap(),
            exp_x,
            "dispatch xor len={len}"
        );

        let va = SimdView::<i8, Scalar, Unaligned, Unmasked, &[i8]>::new(&a).unwrap();
        let vb = SimdView::<i8, Scalar, Unaligned, Unmasked, &[i8]>::new(&b).unwrap();
        assert_eq!(va.reduce_popcount(), exp_s, "scalar single len={len}");
        assert_eq!(
            va.reduce_popcount_and(&vb).unwrap(),
            exp_a,
            "scalar and len={len}"
        );
        assert_eq!(
            va.reduce_popcount_or(&vb).unwrap(),
            exp_o,
            "scalar or len={len}"
        );
        assert_eq!(
            va.reduce_popcount_xor(&vb).unwrap(),
            exp_x,
            "scalar xor len={len}"
        );
    }
}

#[test]
fn issue_404_f32_large_and_length_mismatch() {
    // 0x7F7F_FFFF has 30 set bits; 70_000 * 30 = 2_100_000, and 600_000 * 30 = 18_000_000 > 2^24.
    let val = f32::from_bits(0x7F7F_FFFF);
    let len = 600_000usize;
    let a = vec![val; len];
    let b = vec![f32::from_bits(0x0000_0000); len];
    assert_eq!(reduce_popcount(&a), len * 30);
    assert_eq!(reduce_popcount_and(&a, &a).unwrap(), len * 30);
    assert_eq!(reduce_popcount_or(&a, &b).unwrap(), len * 30);
    assert_eq!(reduce_popcount_xor(&a, &b).unwrap(), len * 30);

    let short = vec![1_i8; 3];
    let long = vec![1_i8; 4];
    assert_eq!(
        reduce_popcount_and(&short, &long),
        Err(SimdError::LengthMismatch)
    );
    assert_eq!(
        reduce_popcount_or(&short, &long),
        Err(SimdError::LengthMismatch)
    );
    assert_eq!(
        reduce_popcount_xor(&short, &long),
        Err(SimdError::LengthMismatch)
    );
}
