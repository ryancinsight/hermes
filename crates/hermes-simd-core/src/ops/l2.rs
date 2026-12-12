//! Shared scaled, widened Euclidean reduction.
mod boundary;

use crate::kernel::SimdReduce;
use crate::scalar::{FloatElement, Scalar};

const BLOCK: usize = 256;

pub(crate) struct L2 {
    exponent: i32,
    sum: f64,
}

impl L2 {
    // SAFETY: caller proves that Arch can execute on this host.
    pub(crate) unsafe fn reduce<T: FloatElement, Arch: SimdReduce<T>>(data: &[T]) -> Self {
        const LOWER: f64 = f64::from_bits(173_u64 << 52); // 2^-850
        const UPPER: f64 = f64::from_bits(1873_u64 << 52); // 2^850

        // Binary32 and narrower have sufficient range in binary64 even
        // after squaring and summing an entire addressable slice.
        // SAFETY: inherited ISA proof.
        let unscaled = unsafe { Self::sum::<T, Arch>(data, 1.0) };
        if core::mem::size_of::<T>() != core::mem::size_of::<f64>() || data.is_empty() {
            return Self {
                exponent: 0,
                sum: unscaled,
            };
        }
        // In this window all potentially lost subnormal products combined
        // contribute < 2^-160 relative error (even with 2^64 lanes).
        // The upper bound leaves ample headroom from overflow. This is a
        // range guard, not a lower-precision arithmetic fast path.
        if (LOWER..=UPPER).contains(&unscaled) {
            return Self {
                exponent: 0,
                sum: unscaled,
            };
        }
        // Outside the proven window, retain the scaled reference algorithm.
        let mut max = 0.0_f64;
        for &x in data {
            let x = x.to_f64().abs();
            if x.is_finite() {
                max = max.max(x);
            }
        }
        let exponent = <f64 as FloatElement>::binary_exponent(max)
            .unwrap_or(0)
            .clamp(-1022, 1022);
        let factor = <f64 as FloatElement>::scale_binary(1.0, -exponent);
        // SAFETY: inherited ISA proof.
        let sum = unsafe { Self::sum::<T, Arch>(data, factor) };
        Self { exponent, sum }
    }

    #[inline]
    unsafe fn sum<T: FloatElement, Arch: SimdReduce<T>>(data: &[T], factor: f64) -> f64 {
        let mut sum = 0.0_f64;
        let mut correction = 0.0_f64;
        for block in data.chunks(BLOCK) {
            // SAFETY: caller proved the ISA; the block is a valid slice.
            let part = unsafe { Arch::wide_l2_sum(block, factor) };
            if sum.is_finite() && part.is_finite() {
                let y = part - correction;
                let next = sum + y;
                correction = (next - sum) - y;
                sum = next;
            } else {
                // NaN dominates infinity independently of block ordering.
                sum += part;
                correction = 0.0;
            }
        }
        sum
    }

    pub(crate) fn norm_sq<T: FloatElement>(&self) -> T {
        let value = if self.exponent == 0 {
            self.sum
        } else {
            <f64 as FloatElement>::scale_binary(self.sum, 2 * self.exponent)
        };
        T::from_f64(value)
    }

    pub(crate) fn norm<T: FloatElement>(&self, data: &[T]) -> T {
        let root = <f64 as Scalar>::sqrt(self.sum);
        // Only the top binade and its immediate overflow neighbors
        // require an exact range decision. Inspect the scaled root before
        // rescaling could destroy this distinction. Nonfinite inputs have
        // a nonfinite root and keep their existing propagation semantics.
        if T::BYTE_WIDTH == 8 {
            if self.exponent > 0 && root.is_finite() {
                let relative = <f64 as FloatElement>::scale_binary(root, self.exponent - 1024);
                if (0.5..=2.0).contains(&relative) {
                    return boundary::norm(data);
                }
            }
        } else if T::BYTE_WIDTH >= 2 && root >= 32768.0 && root.is_finite() {
            // In the top binade of a p-bit destination, grid points
            // are separated by 2^(53-p) binary64 units. Mask off the
            // extra bits and set the half bit to get the nearest tie.
            // The final tie separates MAX from overflow.
            let (limit, precision) = if T::BYTE_WIDTH == 4 {
                (f64::from_bits((1023 + 128) << 52), 24)
            } else if T::from_f64(65536.0).is_finite() {
                (f64::from_bits((1023 + 128) << 52), 8)
            } else {
                (65536.0, 11)
            };
            let step = 1u64 << (53 - precision);
            let midpoint = if root < limit {
                f64::from_bits((root.to_bits() & !(step - 1)) | (step >> 1))
            } else {
                f64::from_bits(limit.to_bits() - (step >> 1))
            };
            // Smaller formats square exactly in binary64. Bound roundoff
            // against the full positive sum S. While 32nu < 1/2 (u=2^-53),
            // each partial is below 2S. The block tree costs <= 2nu S.
            // In each compensated update, rounding part-c, sum+y, next-sum
            // and the residual costs <= 2u S apiece. In particular the
            // correction is <= 4u S (sum rounding plus two subtractions).
            // Charging the prior correction again costs <= 8u S/update
            // including the two additions. Thus 10nu bounds relative sum
            // error. The square root cannot amplify it. 32nu covers root
            // rounding and the change from relative to midpoint units.
            // When this bound reaches 1/2, keep the whole boundary window.
            let error = 16.0 * f64::EPSILON * <f64 as FloatElement>::from_count(data.len());
            if (0.5 * limit..=2.0 * limit).contains(&root)
                && (error >= 0.5 || (root - midpoint).abs() <= limit * error)
            {
                return boundary::norm(data);
            }
        }
        let value = if self.exponent == 0 {
            root
        } else {
            <f64 as FloatElement>::scale_binary(root, self.exponent)
        };
        T::from_f64(value)
    }

    pub(crate) fn is_zero(&self) -> bool {
        self.sum == 0.0
    }

    pub(crate) fn normalization_factors(&self) -> (f64, f64) {
        (
            if self.exponent == 0 {
                1.0
            } else {
                <f64 as FloatElement>::scale_binary(1.0, -self.exponent)
            },
            1.0 / <f64 as Scalar>::sqrt(self.sum),
        )
    }
}

pub(crate) fn wide_l2_sum<T: FloatElement>(data: &[T], factor: f64) -> f64 {
    let mut sums = [0.0_f64; 4];
    let mut groups = data.chunks_exact(4);
    for chunk in &mut groups {
        for i in 0..4 {
            let x = chunk[i].to_f64() * factor;
            sums[i] += x * x;
        }
    }
    let mut sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    for &x in groups.remainder() {
        let x = x.to_f64() * factor;
        sum += x * x;
    }
    sum
}
