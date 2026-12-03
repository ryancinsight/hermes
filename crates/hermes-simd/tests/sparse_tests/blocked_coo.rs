use super::*;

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
