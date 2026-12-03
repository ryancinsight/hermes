use super::*;
use proptest::prelude::*;

proptest! {
    #[test]
    fn prop_validated_csr_single_entry_spmv_matches_reference(
        ncols in 1usize..16,
        col in 0usize..16,
        value in -32i32..32,
        x_value in -32i32..32,
    ) {
        let col = col % ncols;
        let values = [value as f32];
        let cols = [col as i32];
        let row_ptr = [0i32, 1];
        let mut x = vec![0.0f32; ncols];
        x[col] = x_value as f32;
        let mut y = [0.0f32; 1];

        let data = CsrData::new(&values, &cols, &row_ptr, 1, ncols);
        spmv_csr::<f32>(validated(data), &x, &mut y);

        prop_assert_eq!(y[0], values[0] * x[col]);
    }

    #[test]
    fn prop_validated_csr_rejects_generated_bad_column(
        ncols in 1usize..16,
        extra in 0usize..16,
    ) {
        let values = [1.0f32];
        let cols = [(ncols + extra) as i32];
        let row_ptr = [0i32, 1];
        let data = CsrData::new(&values, &cols, &row_ptr, 1, ncols);

        prop_assert_eq!(ValidatedData::new(data).err(), Some(SimdError::IndexOutOfBounds));
    }

    #[test]
    fn prop_validated_sellp_single_slice_spmv_matches_reference(
        values_i in prop::array::uniform4(-16i32..16),
        x_i in prop::array::uniform4(-16i32..16),
        cols_raw in prop::array::uniform4(0usize..4),
    ) {
        let values = values_i.map(|v| v as f32);
        let x = x_i.map(|v| v as f32);
        let cols = cols_raw.map(|c| c as i32);
        let slice_ptr = [0i32, 4];
        let slice_col_count = [1i32];
        let data = SellPData::<f32, 4>::new(
            &values,
            &cols,
            &slice_ptr,
            &slice_col_count,
            4,
            4,
        );
        let mut y = [0.0f32; 4];

        spmv_sellp::<f32, 4>(validated(data), &x, &mut y);

        for row in 0..4 {
            prop_assert_eq!(y[row], values[row] * x[cols_raw[row]]);
        }
    }

    #[test]
    fn prop_validated_bcoo_single_block_spmv_matches_reference(
        block_i in prop::array::uniform4(-8i32..8),
        x_i in prop::array::uniform4(-8i32..8),
        br in 0usize..3,
        bc in 0usize..3,
    ) {
        let block = block_i.map(|v| v as f32);
        let x = x_i.map(|v| v as f32);
        let block_row = [br as i32];
        let block_col = [bc as i32];
        let data = BlockedCooData::<f32, 2, 2>::new(
            &block,
            &block_row,
            &block_col,
            1,
            4,
            4,
        );
        let mut y = [0.0f32; 4];

        spmv_bcoo::<f32, 2, 2>(validated(data), &x, &mut y);

        let mut want = [0.0f32; 4];
        for row in 0..2 {
            for col in 0..2 {
                want[br + row] += block[row * 2 + col] * x[bc + col];
            }
        }
        prop_assert_eq!(y, want);
    }
}
