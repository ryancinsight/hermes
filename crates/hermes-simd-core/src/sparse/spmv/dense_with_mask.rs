//! Dense-with-mask multiplication.

use super::{validate_spmv_sizes, SparseSpMv};
use crate::arch::SimdArch;
use crate::kernel::{SimdArith, SimdLoadStore, SimdMask, SimdReduce};
use crate::mask::PackedMask;
use crate::scalar::Scalar;
use crate::sparse::{DenseWithMask, DenseWithMaskData, SparseView};

/// Accumulate one full vector into its assigned reduction lane group.
///
/// # Safety
/// The backend must be executable. Both pointers must expose a full vector
/// and `mask_bits` may select only lanes within that vector.
#[inline(always)]
unsafe fn accumulate_chunk<T, Arch>(
    values: *const T,
    x: *const T,
    mask_bits: u64,
    acc: Arch::Vector,
) -> Arch::Vector
where
    T: Scalar,
    Arch: SimdLoadStore<T> + SimdArith<T> + SimdMask<T>,
{
    // SAFETY: inputs expose full vectors and the mask is bounded by the caller.
    unsafe {
        let mask = Arch::mask_from_bitmask(mask_bits);
        Arch::masked_fmadd(
            Arch::masked_load_unaligned(values, mask, Arch::zero()),
            Arch::load_unaligned(x),
            acc,
            mask,
        )
    }
}

#[inline(always)]
unsafe fn full_chunk_sum<T, Arch>(
    values: &[T],
    x: &[T],
    mask: &PackedMask<&[u64]>,
    row_offset: usize,
    simd_len: usize,
) -> Arch::Vector
where
    T: Scalar,
    Arch: SimdLoadStore<T> + SimdArith<T> + SimdMask<T>,
{
    let lane_count = Arch::LANE_COUNT;
    let group_lanes = lane_count * 4;
    let lane_mask = u64::MAX >> (64 - lane_count);
    let values = values.as_ptr();
    let x = x.as_ptr();

    // SAFETY: both input slices provide simd_len elements. The loop bounds
    // keep each pointer addition and full load inside those slices. The mask
    // shape was validated at operation entry.
    unsafe {
        let mut acc0 = Arch::zero();
        let mut acc1 = Arch::zero();
        let mut acc2 = Arch::zero();
        let mut acc3 = Arch::zero();

        let unroll_len = (simd_len / group_lanes) * group_lanes;
        for j in (0..unroll_len).step_by(group_lanes) {
            let offset = row_offset + j;
            let [bits0, bits1, bits2, bits3] = if group_lanes <= 64 {
                // One extraction also handles a group straddling mask words.
                let group = mask.lane_bits_in_bounds(offset, group_lanes);
                if group == 0 {
                    continue;
                }
                core::array::from_fn(|i| (group >> (i * lane_count)) & lane_mask)
            } else {
                // Wider backends still use one window per full vector.
                core::array::from_fn(|i| {
                    mask.lane_bits_in_bounds(offset + i * lane_count, lane_count)
                })
            };
            acc0 = accumulate_chunk::<T, Arch>(values.add(j), x.add(j), bits0, acc0);
            let j1 = j + lane_count;
            acc1 = accumulate_chunk::<T, Arch>(values.add(j1), x.add(j1), bits1, acc1);
            let j2 = j + lane_count * 2;
            acc2 = accumulate_chunk::<T, Arch>(values.add(j2), x.add(j2), bits2, acc2);
            let j3 = j + lane_count * 3;
            acc3 = accumulate_chunk::<T, Arch>(values.add(j3), x.add(j3), bits3, acc3);
        }

        let mut acc = Arch::add(Arch::add(acc0, acc1), Arch::add(acc2, acc3));
        for j in (unroll_len..simd_len).step_by(lane_count) {
            let bits = mask.lane_bits_in_bounds(row_offset + j, lane_count);
            if bits != 0 {
                acc = accumulate_chunk::<T, Arch>(values.add(j), x.add(j), bits, acc);
            }
        }
        acc
    }
}

#[inline(always)]
fn scalar_rows<T: Scalar>(data: &DenseWithMaskData<'_, T>, x: &[T], y: &mut [T]) {
    for row in 0..data.nrows {
        let row_offset = row * data.ncols;
        let values = &data.values[row_offset..row_offset + data.ncols];
        let mut sum = T::ZERO;
        for col in 0..data.ncols {
            if data.mask.bit_in_bounds(row_offset + col) {
                sum += values[col] * x[col];
            }
        }
        y[row] += sum;
    }
}

/// Reduce one remainder through exact-prefix masked memory.
///
/// # Safety
/// The host must support `Arch`; `values` and `x` must each expose `tail`
/// elements, `tail < LANE_COUNT`, and `mask_bits` must not select a higher lane.
#[inline(always)]
unsafe fn tail_sum<T, Arch>(values: *const T, x: *const T, tail: usize, mask_bits: u64) -> T
where
    T: Scalar,
    Arch: SimdLoadStore<T> + SimdArith<T> + SimdMask<T> + SimdReduce<T>,
{
    // SAFETY: the caller limits both masks and pointer access to the live tail.
    let active = unsafe { Arch::mask_from_bitmask(mask_bits) };
    let prefix = unsafe { Arch::leading_k_mask(tail) };
    let tail_acc = unsafe {
        Arch::masked_fmadd(
            Arch::masked_load_partial(values, tail, active, Arch::zero()),
            Arch::masked_load_partial(x, tail, prefix, Arch::zero()),
            Arch::zero(),
            active,
        )
    };
    // SAFETY: the parent module's target-feature invariant applies.
    unsafe { Arch::sum_reduce(tail_acc) }
}

impl<T, Arch> SparseSpMv<T> for SparseView<'_, T, DenseWithMask, Arch>
where
    T: Scalar,
    Arch: SimdArch + SimdLoadStore<T> + SimdArith<T> + SimdMask<T> + SimdReduce<T>,
{
    #[inline]
    fn spmv(&self, x: &[T], y: &mut [T]) {
        let data = &self.data;
        validate_spmv_sizes(x.len(), y.len(), data.ncols, data.nrows, "DenseWithMask");
        let matrix_len = data.assert_valid_shape("spmv");
        debug_assert_eq!(matrix_len, data.values.len());

        let lane_count = Arch::LANE_COUNT;
        let masked_tail_threshold = lane_count.div_ceil(2);
        if data.ncols < masked_tail_threshold {
            scalar_rows(data, x, y);
            return;
        }

        let simd_len = (data.ncols / lane_count) * lane_count;
        let tail = data.ncols - simd_len;

        for row in 0..data.nrows {
            let row_offset = row * data.ncols;
            let values = &data.values[row_offset..row_offset + data.ncols];

            // SAFETY: full chunks are inside `values` and `x`; the validated
            // mask shape covers the complete row window.
            let acc_vec =
                unsafe { full_chunk_sum::<T, Arch>(values, x, &data.mask, row_offset, simd_len) };
            // SAFETY: the parent module's target-feature invariant applies.
            let mut acc = unsafe { Arch::sum_reduce(acc_vec) };

            // The measured eight-lane f32 crossover lies between three and
            // four live lanes. Preserve scalar evaluation below a
            // backend-relative half-register threshold.
            if tail < masked_tail_threshold {
                let mut col = simd_len;
                while col < data.ncols {
                    if data.mask.bit_in_bounds(row_offset + col) {
                        acc += values[col] * x[col];
                    }
                    col += 1;
                }
            } else if tail != 0 {
                // SAFETY: both slices expose the exact tail prefix and the
                // validated mask window cannot select a higher lane.
                acc += unsafe {
                    tail_sum::<T, Arch>(
                        values[simd_len..].as_ptr(),
                        x[simd_len..].as_ptr(),
                        tail,
                        data.mask.lane_bits_in_bounds(row_offset + simd_len, tail),
                    )
                };
            }
            y[row] += acc;
        }
    }
}
