//! Sliced ELLPACK multiplication.

use super::{build_index_vector, validate_spmv_sizes, validated_index, SparseSpMv};
use crate::arch::SimdArch;
use crate::kernel::{SimdArith, SimdGather, SimdLoadStore};
use crate::scalar::Scalar;
use crate::sparse::{SellP, SellPData, SparseView, Validated};

// Bound the scalar fallback's scratch space independently of the slice stride.
const SCALAR_TILE_ROWS: usize = 1024;

fn spmv_scalar<T, const C: usize, const TILE: usize>(
    data: &SellPData<'_, T, C>,
    x: &[T],
    y: &mut [T],
) where
    T: Scalar,
{
    for (slice, outputs) in y.chunks_mut(C).enumerate() {
        let col_count = validated_index(data.slice_col_count[slice]);
        let start_offset = validated_index(data.slice_ptr[slice]);

        for (tile, outputs) in outputs.chunks_mut(TILE).enumerate() {
            let mut scratch = [T::ZERO; TILE];
            let rows = &mut scratch[..outputs.len()];
            for col in 0..col_count {
                let offset = start_offset + col * C + tile * TILE;
                let end = offset + rows.len();
                let values = &data.values[offset..end];
                let columns = &data.col_indices[offset..end];
                for ((acc, &value), &col_idx) in rows.iter_mut().zip(values).zip(columns) {
                    // SAFETY: validation and the size check prove this index lies inside x.
                    *acc += value * unsafe { *x.get_unchecked(validated_index(col_idx)) };
                }
            }
            for (output, &acc) in outputs.iter_mut().zip(rows.iter()) {
                *output += acc;
            }
        }
    }
}

/// # Safety
/// The host must support `Arch`, the storage at `offset` must hold one
/// complete lane block, and every gathered index must be in bounds of `x`.
#[inline(always)]
unsafe fn accumulate_column<T, Arch, const C: usize>(
    data: &SellPData<'_, T, C>,
    x: *const T,
    offset: usize,
    accumulator: Arch::Vector,
) -> Arch::Vector
where
    T: Scalar,
    Arch: SimdLoadStore<T> + SimdArith<T> + SimdGather<T>,
{
    // SAFETY: the caller supplies the complete lane window and gather bounds.
    unsafe {
        let values = Arch::load_unaligned(data.values[offset..].as_ptr());
        let columns = build_index_vector::<T, Arch>(&data.col_indices[offset..offset + C]);
        Arch::fmadd(values, Arch::gather(x, columns), accumulator)
    }
}

/// Vectorized SELL-p multiplication when `Arch::LANE_COUNT == C`.
///
/// # Safety
/// The host must implement `Arch`. `data` must be validated so all gathered
/// columns and slice windows are in bounds, and `x`/`y` must satisfy its shape.
unsafe fn spmv_vectorized<T, const C: usize, Arch>(data: &SellPData<'_, T, C>, x: &[T], y: &mut [T])
where
    T: Scalar,
    Arch: SimdArch + SimdLoadStore<T> + SimdArith<T> + SimdGather<T>,
{
    assert_eq!(
        Arch::LANE_COUNT,
        C,
        "spmv_vectorized requires Arch::LANE_COUNT == C"
    );
    for slice in 0..data.nslices() {
        let col_count = validated_index(data.slice_col_count[slice]);
        let start_offset = validated_index(data.slice_ptr[slice]);
        let x_ptr = x.as_ptr();
        let mut acc0 = Arch::zero();
        let mut acc1 = Arch::zero();
        let mut acc2 = Arch::zero();
        let mut acc3 = Arch::zero();

        let unroll = (col_count / 4) * 4;
        let mut col = 0;
        while col < unroll {
            let offset = start_offset + col * C;
            // SAFETY: the group consists of four complete storage columns.
            unsafe {
                acc0 = accumulate_column::<T, Arch, C>(data, x_ptr, offset, acc0);
                acc1 = accumulate_column::<T, Arch, C>(data, x_ptr, offset + C, acc1);
                acc2 = accumulate_column::<T, Arch, C>(data, x_ptr, offset + C * 2, acc2);
                acc3 = accumulate_column::<T, Arch, C>(data, x_ptr, offset + C * 3, acc3);
            }
            col += 4;
        }

        let mut acc = unsafe { Arch::add(Arch::add(acc0, acc1), Arch::add(acc2, acc3)) };
        while col < col_count {
            let offset = start_offset + col * C;
            // SAFETY: the caller proves this complete vector window and gather.
            acc = unsafe { accumulate_column::<T, Arch, C>(data, x_ptr, offset, acc) };
            col += 1;
        }

        let row_idx = slice * C;
        if row_idx + C <= y.len() {
            // SAFETY: the complete C-lane destination lies inside y.
            unsafe {
                let y_ptr = y.as_mut_ptr().add(row_idx);
                let y_vec = Arch::load_unaligned(y_ptr);
                Arch::store_unaligned(y_ptr, Arch::add(y_vec, acc));
            }
        } else {
            let mut temp = [T::ZERO; C];
            // SAFETY: temp has exactly C == LANE_COUNT elements.
            unsafe { Arch::store_unaligned(temp.as_mut_ptr(), acc) };
            for row in 0..y.len() - row_idx {
                y[row_idx + row] += temp[row];
            }
        }
    }
}

impl<T, const C: usize, Arch> SparseSpMv<T> for SparseView<'_, T, Validated<SellP<C>>, Arch>
where
    T: Scalar,
    Arch: SimdArch + SimdLoadStore<T> + SimdArith<T> + SimdGather<T>,
{
    #[inline]
    fn spmv(&self, x: &[T], y: &mut [T]) {
        let data = self.data.storage();
        validate_spmv_sizes(x.len(), y.len(), data.ncols, data.nrows, "SellP");
        let y = &mut y[..data.nrows];

        if Arch::LANE_COUNT == C {
            // SAFETY: validated storage proves every gather and slice window;
            // the entry checks establish x/y shape compatibility.
            unsafe { spmv_vectorized::<T, C, Arch>(data, x, y) };
        } else if C <= SCALAR_TILE_ROWS {
            spmv_scalar::<T, C, C>(data, x, y);
        } else {
            spmv_scalar::<T, C, SCALAR_TILE_ROWS>(data, x, y);
        }
    }
}
