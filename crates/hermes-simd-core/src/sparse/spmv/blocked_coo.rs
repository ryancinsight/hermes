//! Blocked coordinate multiplication.

use super::{validate_spmv_sizes, validated_index, SparseSpMv};
use crate::arch::SimdArch;
use crate::kernel::{SimdArith, SimdLoadStore, SimdReduce};
use crate::scalar::Scalar;
use crate::sparse::{BlockedCoo, SparseView, Validated};

/// # Safety
/// The host must support `Arch`. The block width must be exactly one or two
/// full vectors, and `x` must contain that many elements.
#[inline(always)]
unsafe fn spmv_vectorized_block<T, Arch, const BN: usize>(block: &[T], x: &[T], y: &mut [T])
where
    T: Scalar,
    Arch: SimdLoadStore<T> + SimdArith<T> + SimdReduce<T>,
{
    let lanes = Arch::LANE_COUNT;
    // SAFETY: both the input window and each row contain complete vectors.
    unsafe {
        let x_ptr = x.as_ptr();
        let x_low = Arch::load_unaligned(x_ptr);
        let x_high = if BN == 2 * lanes {
            Arch::load_unaligned(x_ptr.add(lanes))
        } else {
            x_low
        };
        for (values, output) in block.chunks_exact(BN).zip(y) {
            let ptr = values.as_ptr();
            let low = Arch::mul(Arch::load_unaligned(ptr), x_low);
            let products = if BN == 2 * lanes {
                let high = Arch::mul(Arch::load_unaligned(ptr.add(lanes)), x_high);
                Arch::add(low, high)
            } else {
                low
            };
            *output += Arch::sum_reduce(products);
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

        if BM == 0 || data.nblocks == 0 {
            return;
        }
        if BN == 0 {
            // Preserve the addition of an empty dot product to each stored row.
            for &row in &data.block_row[..data.nblocks] {
                let row = validated_index(row);
                for output in &mut y[row..row + BM] {
                    *output += T::ZERO;
                }
            }
            return;
        }

        let lanes = Arch::LANE_COUNT;
        let offsets = data.block_row[..data.nblocks]
            .iter()
            .zip(&data.block_col[..data.nblocks]);
        for (block, (&row, &col)) in data.blocks.chunks_exact(BM * BN).zip(offsets) {
            let row = validated_index(row);
            let col = validated_index(col);
            // SAFETY: validated origins bound each window by the matrix
            // dimensions, which the entry size checks bound by x and y.
            let (outputs, input) = unsafe {
                (
                    y.get_unchecked_mut(row..row + BM),
                    x.get_unchecked(col..col + BN),
                )
            };

            if BN == lanes || BN == 2 * lanes {
                // SAFETY: the view proves ISA support and each block row and
                // input window contains one or two full vectors.
                unsafe { spmv_vectorized_block::<T, Arch, BN>(block, input, outputs) };
            } else {
                for (values, output) in block.chunks_exact(BN).zip(outputs) {
                    let sum = values
                        .iter()
                        .zip(input)
                        .fold(T::ZERO, |sum, (&value, &input)| sum + value * input);
                    *output += sum;
                }
            }
        }
    }
}
