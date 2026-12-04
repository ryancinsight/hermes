//! Blocked coordinate multiplication.

use super::{validate_spmv_sizes, validated_index, SparseSpMv};
use crate::arch::SimdArch;
use crate::kernel::{SimdArith, SimdLoadStore, SimdReduce};
use crate::scalar::Scalar;
use crate::sparse::{BlockedCoo, BlockedCooData, SparseView, Validated};

/// # Safety
/// The host must support `Arch`, the storage and the input/output sizes
/// must be validated, and `BN` must be one lane width (two for `DOUBLE`).
#[inline(always)]
unsafe fn spmv_vectorized<T, Arch, const BM: usize, const BN: usize, const DOUBLE: bool>(
    data: &BlockedCooData<'_, T, BM, BN>,
    x: &[T],
    y: &mut [T],
) where
    T: Scalar,
    Arch: SimdLoadStore<T> + SimdArith<T> + SimdReduce<T>,
{
    if BM == 0 {
        return;
    }

    let lanes = Arch::LANE_COUNT;
    let offsets = data.block_row[..data.nblocks]
        .iter()
        .zip(&data.block_col[..data.nblocks]);
    for (block, (&row, &col)) in data.blocks.chunks_exact(BM * BN).zip(offsets) {
        let row = validated_index(row);
        let col = validated_index(col);
        // SAFETY: each column window lies inside x. Each row holds one or two
        // complete vectors according to the const specialization.
        unsafe {
            let x_ptr = x.as_ptr().add(col);
            let x_low = Arch::load_unaligned(x_ptr);
            let x_high = if DOUBLE {
                Arch::load_unaligned(x_ptr.add(lanes))
            } else {
                x_low
            };
            for (values, output) in block.chunks_exact(BN).zip(&mut y[row..row + BM]) {
                let ptr = values.as_ptr();
                let low = Arch::mul(Arch::load_unaligned(ptr), x_low);
                let products = if DOUBLE {
                    let high = Arch::mul(Arch::load_unaligned(ptr.add(lanes)), x_high);
                    Arch::add(low, high)
                } else {
                    low
                };
                *output += Arch::sum_reduce(products);
            }
        }
    }
}

impl<T, const BM: usize, const BN: usize, Arch> SparseSpMv<T>
    for SparseView<'_, T, Validated<BlockedCoo<BM, BN>>, Arch>
where
    T: Scalar,
    Arch: SimdArch + SimdLoadStore<T> + SimdArith<T> + SimdReduce<T>,
{
    #[inline(always)]
    fn spmv(&self, x: &[T], y: &mut [T]) {
        let data = self.data.storage();
        validate_spmv_sizes(x.len(), y.len(), data.ncols, data.nrows, "BlockedCoo");

        let block_size = BM * BN;
        let lane_count = Arch::LANE_COUNT;

        if BN == lane_count {
            // SAFETY: the view and size checks prove the bounds and ISA
            // capability. This block width holds one full vector.
            unsafe { spmv_vectorized::<T, Arch, BM, BN, false>(data, x, y) };
        } else if BN == lane_count * 2 {
            // SAFETY: the same validated bounds cover two complete vectors.
            unsafe { spmv_vectorized::<T, Arch, BM, BN, true>(data, x, y) };
        } else {
            // SAFETY: validated block coordinates plus the entry size checks
            // keep every raw-pointer access inside its source or destination.
            unsafe {
                let x_ptr = x.as_ptr();
                let y_ptr = y.as_mut_ptr();
                for b in 0..data.nblocks {
                    let block_row = data.block_row[b] as usize;
                    let block_col = data.block_col[b] as usize;
                    let block_ptr = data.blocks.as_ptr().add(b * block_size);

                    for row in 0..BM {
                        let row_ptr = block_ptr.add(row * BN);
                        let mut sum = T::ZERO;
                        for col in 0..BN {
                            sum += *row_ptr.add(col) * *x_ptr.add(block_col + col);
                        }
                        *y_ptr.add(block_row + row) += sum;
                    }
                }
            }
        }
    }
}
