use super::*;

#[test]
fn test_sparse_validate_csr_bounds() {
    use hermes_simd_core::sparse::types::SparseValidate;

    // Normal valid CSR
    let values = [1.0f32, 2.0];
    let col_indices = [0i32, 1];
    let row_ptr = [0i32, 1, 2];
    let data = CsrData::new(&values[..], &col_indices[..], &row_ptr[..], 2, 2);
    assert!(data.validate().is_ok());

    // Out of bounds column index
    let col_indices_bad = [0i32, 2]; // ncols is 2, index 2 is out of bounds
    let data_bad_col = CsrData::new(&values[..], &col_indices_bad[..], &row_ptr[..], 2, 2);
    assert_eq!(data_bad_col.validate(), Err(SimdError::IndexOutOfBounds));

    // Negative column index
    let col_indices_neg = [-1i32, 1];
    let data_neg_col = CsrData::new(&values[..], &col_indices_neg[..], &row_ptr[..], 2, 2);
    assert_eq!(data_neg_col.validate(), Err(SimdError::IndexOutOfBounds));

    // Mismatched length between values and col_indices
    let col_indices_short = [0i32];
    let data_short_col = CsrData::new(&values[..], &col_indices_short[..], &row_ptr[..], 2, 2);
    assert_eq!(data_short_col.validate(), Err(SimdError::LengthMismatch));

    // Mismatched length of row_ptr (needs nrows + 1)
    let row_ptr_short = [0i32, 1];
    let data_short_row = CsrData::new(&values[..], &col_indices[..], &row_ptr_short[..], 2, 2);
    assert_eq!(data_short_row.validate(), Err(SimdError::LengthMismatch));

    // row_ptr does not start at 0
    let row_ptr_not_zero = [1i32, 1, 2];
    let data_not_zero_row =
        CsrData::new(&values[..], &col_indices[..], &row_ptr_not_zero[..], 2, 2);
    assert_eq!(
        data_not_zero_row.validate(),
        Err(SimdError::IndexOutOfBounds)
    );

    // last row_ptr does not match values length
    let row_ptr_bad_last = [0i32, 1, 3];
    let data_bad_last = CsrData::new(&values[..], &col_indices[..], &row_ptr_bad_last[..], 2, 2);
    assert_eq!(data_bad_last.validate(), Err(SimdError::LengthMismatch));

    for offsets in [[0, 3, 2], [0, -1, 2]] {
        let data = CsrData::new(&values, &col_indices, &offsets, 2, 2);
        assert_eq!(data.validate(), Err(SimdError::IndexOutOfBounds));
    }

    let row_count_overflow = CsrData::new(&values, &col_indices, &[], usize::MAX, 2);
    assert_eq!(
        row_count_overflow.validate(),
        Err(SimdError::LengthMismatch)
    );
}

#[test]
fn test_sparse_validate_sellp_bounds() {
    use hermes_simd_core::sparse::types::SparseValidate;

    // Normal valid SELL-p
    let values = [1.0f32, 2.0, 3.0, 4.0];
    let col_indices = [0i32, 1, 2, 3];
    let slice_ptr = [0i32, 4];
    let slice_col_count = [1i32];
    let data = SellPData::<f32, 4>::new(
        &values[..],
        &col_indices[..],
        &slice_ptr[..],
        &slice_col_count[..],
        4,
        4,
    );
    assert!(data.validate().is_ok());

    // Bad col index
    let col_indices_bad = [0i32, 1, 4, 3]; // ncols is 4, 4 is out of bounds
    let data_bad_col = SellPData::<f32, 4>::new(
        &values[..],
        &col_indices_bad[..],
        &slice_ptr[..],
        &slice_col_count[..],
        4,
        4,
    );
    assert_eq!(data_bad_col.validate(), Err(SimdError::IndexOutOfBounds));
}

#[test]
fn test_sparse_validate_bcoo_bounds() {
    use hermes_simd_core::sparse::types::SparseValidate;

    let block: Vec<f32> = vec![
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let block_row = [0i32];
    let block_col = [0i32];
    let data = BlockedCooData::<f32, 4, 4>::new(&block, &block_row, &block_col, 1, 4, 4);
    assert!(data.validate().is_ok());

    // Out of bounds block row
    let block_row_bad = [2i32]; // 2 + BM (4) = 6 > nrows (4)
    let data_bad_row =
        BlockedCooData::<f32, 4, 4>::new(&block, &block_row_bad[..], &block_col, 1, 4, 4);
    assert_eq!(data_bad_row.validate(), Err(SimdError::IndexOutOfBounds));

    // Out of bounds block col
    let block_col_bad = [1i32]; // 1 + BN (4) = 5 > ncols (4)
    let data_bad_col =
        BlockedCooData::<f32, 4, 4>::new(&block, &block_row, &block_col_bad[..], 1, 4, 4);
    assert_eq!(data_bad_col.validate(), Err(SimdError::IndexOutOfBounds));
}

#[cfg(target_pointer_width = "64")]
#[test]
fn test_validators_accept_columns_beyond_i32_range() {
    // Exact `usize`-side column validation: with 2^32 + 5 columns the old
    // `ncols as i32` bound wrapped to 5 and misreported the (valid) column 6.
    let ncols = (1usize << 32) + 5;
    let values = [1.0f32; 4];
    let col_indices = [6i32, 1, 2, 3];
    let row_ptr = [0i32, 4];
    let data = CsrData::new(&values[..], &col_indices[..], &row_ptr[..], 1, ncols);
    assert_eq!(
        hermes_simd_core::sparse::types::SparseValidate::validate(&data),
        Ok(())
    );
}

// ─────────────────────────────────────────────────────────────────────────────
// elementwise_mul_dense dense-operand guards
//
// `SparseView::from_sellp` is safe and `SellPData`/`BlockedCooData` fields are
// `pub`, so these guards are the only barrier between a malformed descriptor
// and the unchecked SIMD loads/gathers inside the kernels. The pathological
// dimension descriptors below use tiny real buffers on purpose: the defect
// they pin is a *wrapped* dimension product passing a vacuous guard, not a
// large allocation.
// ─────────────────────────────────────────────────────────────────────────────

/// One-slice SELL-P fixture: `C = 4`, one stored column, 4x4 logical shape.
fn sellp_unit_fixture() -> ([f32; 4], [i32; 4], [i32; 2], [i32; 1]) {
    ([1.0f32, 2.0, 3.0, 4.0], [0i32, 1, 2, 3], [0i32, 4], [1i32])
}

#[test]
#[should_panic(expected = "SELL-p elementwise_mul_dense: dense len 15 < nrows * ncols = 16")]
fn test_sellp_elementwise_rejects_short_dense() {
    let (values, col_indices, slice_ptr, slice_col_count) = sellp_unit_fixture();
    let data = SellPData::new(&values, &col_indices, &slice_ptr, &slice_col_count, 4, 4);
    let view = SparseView::<f32, SellP<4>, Scalar>::from_sellp(data);
    let dense = [1.0f32; 15]; // one element short of nrows * ncols
    let mut out = [0.0f32; 4];
    view.elementwise_mul_dense(&dense, &mut out);
}

#[cfg(target_pointer_width = "64")]
#[test]
#[should_panic(expected = "SELL-p elementwise_mul_dense: nrows * ncols overflows usize")]
fn test_sellp_elementwise_rejects_dimension_product_overflow() {
    let (values, col_indices, slice_ptr, slice_col_count) = sellp_unit_fixture();
    // 4 * (2^62 + 1) wraps `usize`: an unchecked guard would compare the dense
    // length against the wrapped product (4) and pass vacuously.
    let ncols = (1usize << 62) + 1;
    let data = SellPData::new(
        &values,
        &col_indices,
        &slice_ptr,
        &slice_col_count,
        4,
        ncols,
    );
    let view = SparseView::<f32, SellP<4>, Scalar>::from_sellp(data);
    let dense = [1.0f32; 4];
    let mut out = [0.0f32; 4];
    view.elementwise_mul_dense(&dense, &mut out);
}

#[cfg(target_pointer_width = "64")]
#[test]
#[should_panic(expected = "exceeds i32 gather indices")]
fn test_sellp_elementwise_rejects_flat_index_beyond_i32() {
    let (values, col_indices, slice_ptr, slice_col_count) = sellp_unit_fixture();
    // 1 x (2^32 + 5): the product does not overflow `usize`, but flat element
    // indices no longer fit the `i32` gather-index lanes, so `as i32`
    // narrowing would wrap them into arbitrary (possibly negative) offsets.
    let ncols = (1usize << 32) + 5;
    let data = SellPData::new(
        &values,
        &col_indices,
        &slice_ptr,
        &slice_col_count,
        1,
        ncols,
    );
    let view = SparseView::<f32, SellP<4>, Scalar>::from_sellp(data);
    let dense = [1.0f32; 4];
    let mut out = [0.0f32; 4];
    view.elementwise_mul_dense(&dense, &mut out);
}

#[cfg(target_pointer_width = "64")]
#[test]
#[should_panic(expected = "BlockedCoo elementwise_mul_dense: nrows * ncols overflows usize")]
fn test_blocked_coo_elementwise_rejects_dimension_product_overflow() {
    let block = [1.0f32; 4];
    let block_row = [0i32];
    let block_col = [0i32];
    // 2^32 x 2^32 wraps the dense-extent product to zero in release builds; an
    // unchecked guard would then accept any dense buffer and the per-block
    // extent checks would pass against the huge (unwrapped) dimensions.
    let huge = 1usize << 32;
    let data = BlockedCooData::<f32, 2, 2>::new(&block, &block_row, &block_col, 1, huge, huge);
    let view = SparseView::<f32, BlockedCoo<2, 2>, Scalar>::from_blocked_coo(data);
    let dense = [1.0f32; 4];
    let mut out = [0.0f32; 4];
    view.elementwise_mul_dense(&dense, &mut out);
}

#[test]
fn test_blocked_coo_validate_rejects_block_count_overflow() {
    // `nblocks * BM * BN` wraps `usize`. Pre-fix, `validate` panicked on the
    // overflow in debug builds and compared against the wrapped product in
    // release builds; its contract is a typed error in both.
    let block = [1.0f32; 4];
    let block_row = [0i32];
    let block_col = [0i32];
    let data =
        BlockedCooData::<f32, 2, 2>::new(&block, &block_row, &block_col, usize::MAX / 2, 4, 4);
    assert_eq!(
        hermes_simd_core::sparse::types::SparseValidate::validate(&data),
        Err(SimdError::LengthMismatch)
    );
}
