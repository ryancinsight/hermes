//! Compressed Sparse Row multiplication.

use super::{build_index_vector, validate_spmv_sizes, SparseScaledSpMv, SparseSpMv};
use crate::arch::SimdArch;
use crate::kernel::{SimdArith, SimdGather, SimdLoadStore, SimdReduce};
use crate::scalar::Scalar;
use crate::sparse::{Csr, SparseView, Validated};

impl<T, Arch> SparseSpMv<T> for SparseView<'_, T, Validated<Csr>, Arch>
where
    T: Scalar,
    Arch: SimdArch + SimdLoadStore<T> + SimdArith<T> + SimdGather<T> + SimdReduce<T>,
{
    #[inline(always)]
    fn spmv(&self, x: &[T], y: &mut [T]) {
        self.accumulate_rows(x, y, |dot| dot);
    }
}

impl<T, Arch> SparseScaledSpMv<T> for SparseView<'_, T, Validated<Csr>, Arch>
where
    T: Scalar,
    Arch: SimdArch + SimdLoadStore<T> + SimdArith<T> + SimdGather<T> + SimdReduce<T>,
{
    #[inline(always)]
    fn spmv_scaled(&self, alpha: T, x: &[T], y: &mut [T]) {
        if alpha == T::ZERO {
            let data = self.data.storage();
            validate_spmv_sizes(x.len(), y.len(), data.ncols, data.nrows, "CSR");
            return;
        }
        self.accumulate_rows(x, y, |dot| alpha * dot);
    }
}

impl<T, Arch> SparseView<'_, T, Validated<Csr>, Arch>
where
    T: Scalar,
    Arch: SimdArch + SimdLoadStore<T> + SimdArith<T> + SimdGather<T> + SimdReduce<T>,
{
    /// Adds `contribution(row . x)` to `y[r]` for every non-empty row `r`; the
    /// closure is monomorphized into the one shared row loop.
    #[inline(always)]
    fn accumulate_rows(&self, x: &[T], y: &mut [T], contribution: impl Fn(T) -> T) {
        let data = self.data.storage();
        validate_spmv_sizes(x.len(), y.len(), data.ncols, data.nrows, "CSR");

        // Validation fixes the first offset at zero. Reuse each row end as
        // the next row's start so the pass reads one new offset per row.
        let mut start = 0;
        for (output, &end) in y.iter_mut().zip(&data.row_ptr[1..]) {
            let end = csr_index(end);
            if start != end {
                let values = &data.values[start..end];
                let columns = &data.col_indices[start..end];

                // SAFETY: the view establishes target support and validated CSR
                // bounds. The size check puts each referenced column inside x.
                let dot = unsafe { row_dot::<T, Arch>(values, columns, x) };
                *output += contribution(dot);
            }
            start = end;
        }
    }
}

#[inline(always)]
fn csr_index(index: i32) -> usize {
    usize::try_from(index.cast_unsigned()).expect("invariant: validated CSR indices fit usize")
}

/// # Safety
/// The architecture must be executable, and columns must be valid indices
/// into `x` with one column per stored value.
#[inline(always)]
unsafe fn row_dot<T, Arch>(values: &[T], columns: &[i32], x: &[T]) -> T
where
    T: Scalar,
    Arch: SimdArch + SimdLoadStore<T> + SimdArith<T> + SimdGather<T> + SimdReduce<T>,
{
    let lanes = Arch::LANE_COUNT;
    let x_ptr = x.as_ptr();
    let mut value_groups = values.chunks_exact(lanes * 4);
    let mut column_groups = columns.chunks_exact(lanes * 4);

    // SAFETY: the caller establishes ISA support and gather bounds. Chunking
    // gives the four complete blocks in each group, plus complete residual
    // blocks and paired scalars at the end.
    unsafe {
        let mut acc0 = Arch::zero();
        let mut acc1 = Arch::zero();
        let mut acc2 = Arch::zero();
        let mut acc3 = Arch::zero();
        for (values, columns) in value_groups.by_ref().zip(column_groups.by_ref()) {
            acc0 = accumulate_block::<T, Arch>(x_ptr, values, columns, acc0);
            acc1 = accumulate_block::<T, Arch>(x_ptr, &values[lanes..], &columns[lanes..], acc1);
            acc2 = accumulate_block::<T, Arch>(
                x_ptr,
                &values[lanes * 2..],
                &columns[lanes * 2..],
                acc2,
            );
            acc3 = accumulate_block::<T, Arch>(
                x_ptr,
                &values[lanes * 3..],
                &columns[lanes * 3..],
                acc3,
            );
        }

        let mut vector = Arch::add(Arch::add(acc0, acc1), Arch::add(acc2, acc3));
        let mut value_blocks = value_groups.remainder().chunks_exact(lanes);
        let mut column_blocks = column_groups.remainder().chunks_exact(lanes);
        for (values, columns) in value_blocks.by_ref().zip(column_blocks.by_ref()) {
            vector = accumulate_block::<T, Arch>(x_ptr, values, columns, vector);
        }

        let mut dot = Arch::sum_reduce(vector);
        for (&value, &column) in value_blocks
            .remainder()
            .iter()
            .zip(column_blocks.remainder())
        {
            dot += value * *x.get_unchecked(csr_index(column));
        }
        dot
    }
}

/// # Safety
/// The backend must be executable, both slices must supply a complete lane
/// block, and the column indices in that block must be valid offsets from x.
#[inline(always)]
unsafe fn accumulate_block<T, Arch>(
    x: *const T,
    values: &[T],
    columns: &[i32],
    accumulator: Arch::Vector,
) -> Arch::Vector
where
    T: Scalar,
    Arch: SimdLoadStore<T> + SimdArith<T> + SimdGather<T>,
{
    // SAFETY: the caller provides a whole block and valid gather offsets on
    // this ISA. The backend accepts an unaligned load from the values slice.
    unsafe {
        let indices = build_index_vector::<T, Arch>(columns);
        Arch::fmadd(
            Arch::gather(x, indices),
            Arch::load_unaligned(values.as_ptr()),
            accumulator,
        )
    }
}
