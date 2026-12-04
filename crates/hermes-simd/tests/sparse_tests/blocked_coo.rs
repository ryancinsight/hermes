use super::*;

#[test]
fn scalar_blocks_preserve_row_reduction_and_ignore_trailing_storage() {
    let values = [
        1.0e20f32,
        1.0,
        -1.0e20, // Block 0, row 0.
        1.0,
        2.0,
        3.0, // Block 0, row 1.
        1.0,
        2.0,
        3.0, // Block 1, row 0.
        4.0,
        5.0,
        6.0, // Block 1, row 1.
        f32::NAN,
        f32::NAN,
        f32::NAN,
        f32::NAN,
        f32::NAN,
        f32::NAN,
    ];
    let data = BlockedCooData::<f32, 2, 3>::new(&values, &[1, 1, -1], &[2, 1, -1], 2, 3, 5);
    let mut output = [17.0, 19.0, 23.0, 29.0];
    spmv_bcoo(validated(data), &[2.0, 1.0, 1.0, 1.0, 1.0], &mut output);
    assert_eq!(output, [17.0, 25.0, 44.0, 29.0]);
}

#[test]
fn zero_width_block_adds_zero_to_its_covered_rows() {
    let data = BlockedCooData::<f32, 2, 0>::new(&[], &[1], &[0], 1, 3, 0);
    let mut output = [-0.0f32; 4];
    spmv_bcoo(validated(data), &[], &mut output);
    assert_eq!(output.map(f32::to_bits), [0x8000_0000, 0, 0, 0x8000_0000]);
}

#[test]
fn block_origins_are_checked_without_wrapping_the_extent() {
    let tall = BlockedCooData::<f32, { usize::MAX }, 0>::new(&[], &[1], &[0], 1, usize::MAX, 0);
    let wide = BlockedCooData::<f32, 0, { usize::MAX }>::new(&[], &[0], &[1], 1, 0, usize::MAX);
    assert_eq!(
        ValidatedData::new(tall).err(),
        Some(SimdError::IndexOutOfBounds)
    );
    assert_eq!(
        ValidatedData::new(wide).err(),
        Some(SimdError::IndexOutOfBounds)
    );

    for (origin, valid) in [(i32::MAX, true), (i32::MIN, false), (-1, false)] {
        let offsets = [origin];
        let data =
            BlockedCooData::<f32, 1, 1>::new(&[1.0], &offsets, &offsets, 1, usize::MAX, usize::MAX);
        assert_eq!(ValidatedData::new(data).is_ok(), valid);
    }
}

#[test]
fn empty_blocked_coo_does_not_compute_a_block_extent() {
    let data = BlockedCooData::<f32, { usize::MAX }, 2>::new(&[], &[], &[], 0, 1, 1);
    let mut output = [27.0f32];
    spmv_bcoo(validated(data), &[13.0], &mut output);
    assert_eq!(output, [27.0]);
}

#[test]
fn test_blocked_coo_4x4_spmv() {
    // 4x4 identity matrix as one 4x4 block
    let block: Vec<f32> = vec![
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let block_row = [0i32];
    let block_col = [0i32];
    let data = BlockedCooData::new(&block[..], &block_row[..], &block_col[..], 1, 4, 4);
    let x = [2.0f32, 3.0, 5.0, 7.0];
    let mut y = [0.0f32; 4];
    spmv_bcoo::<f32, 4, 4>(validated(data), &x, &mut y);
    assert_eq!(y, x);
}

#[test]
fn test_blocked_coo_simd_branch_matches_scalar_reference() {
    // `BN = 8` triggers a SIMD branch on common hosts (AVX2 lane=8 → 1×; NEON /
    // scalar lane=4 → 2×), exercising the now-live runtime-dispatched BCOO SIMD
    // path (previously hardcoded to ScalarArch). Dyadic-exact entries keep the
    // SIMD reduction order bit-identical to the sequential reference.
    const BM: usize = 2;
    const BN: usize = 8;
    let nrows = 2usize;
    let ncols = 16usize;
    let nblocks = 2usize;
    // Two 2×8 blocks: block 0 at (row 0, col 0), block 1 at (row 0, col 8).
    let block: Vec<f32> = (0..nblocks * BM * BN)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.5)
        .collect();
    let block_row = [0i32, 0i32];
    let block_col = [0i32, 8i32];
    let x: Vec<f32> = (0..ncols).map(|i| (i % 5) as f32 - 2.0).collect();

    let mut want = vec![0.0f32; nrows];
    for b in 0..nblocks {
        let br = block_row[b] as usize;
        let bc = block_col[b] as usize;
        for i in 0..BM {
            let mut acc = 0.0f32;
            for j in 0..BN {
                acc += block[b * BM * BN + i * BN + j] * x[bc + j];
            }
            want[br + i] += acc;
        }
    }

    let data = BlockedCooData::new(
        &block[..],
        &block_row[..],
        &block_col[..],
        nblocks,
        nrows,
        ncols,
    );
    let mut y = vec![0.0f32; nrows];
    spmv_bcoo::<f32, BM, BN>(validated(data), &x, &mut y);
    assert_eq!(y, want, "BCOO SIMD spmv must match scalar reference");
}

#[test]
fn test_blocked_coo_simd_double_lane_branch_matches_scalar_reference() {
    // `BN = 16` triggers the `BN == lane_count * 2` SIMD branch on an AVX2 host
    // (lane = 8 → 2×) and the `BN == lane_count` branch on an AVX-512 host
    // (lane = 16 → 1×) — the native AVX-512 lane width. Both are real
    // runtime-dispatched SIMD paths through `dispatch_spmv_bcoo`. Dyadic-exact
    // entries keep every partial sum exact in f32, so the SIMD reduction (two
    // half-width products summed lane-wise, then horizontally reduced) is
    // bit-identical to the sequential scalar reference.
    const BM: usize = 2;
    const BN: usize = 16;
    let nrows = 2usize;
    let ncols = 32usize;
    let nblocks = 2usize;
    // Two 2×16 blocks: block 0 at (row 0, col 0), block 1 at (row 0, col 16).
    let block: Vec<f32> = (0..nblocks * BM * BN)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.5)
        .collect();
    let block_row = [0i32, 0i32];
    let block_col = [0i32, 16i32];
    let x: Vec<f32> = (0..ncols).map(|i| (i % 5) as f32 - 2.0).collect();

    let mut want = vec![0.0f32; nrows];
    for b in 0..nblocks {
        let br = block_row[b] as usize;
        let bc = block_col[b] as usize;
        for i in 0..BM {
            let mut acc = 0.0f32;
            for j in 0..BN {
                acc += block[b * BM * BN + i * BN + j] * x[bc + j];
            }
            want[br + i] += acc;
        }
    }

    let data = BlockedCooData::new(
        &block[..],
        &block_row[..],
        &block_col[..],
        nblocks,
        nrows,
        ncols,
    );
    let mut y = vec![0.0f32; nrows];
    spmv_bcoo::<f32, BM, BN>(validated(data), &x, &mut y);
    assert_eq!(
        y, want,
        "BCOO double-lane SIMD spmv must match scalar reference"
    );
}
