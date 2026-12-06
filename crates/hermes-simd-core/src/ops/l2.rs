//! Shared scaled, widened Euclidean reduction.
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
        // Narrower formats have enough exponent range in binary64 even after
        // squaring and summing an entire addressable slice.
        // FloatElement is sealed: only f64 and its transparent F64 wrapper
        // occupy eight bytes. MAX_VALUE is not a finite-format discriminator.
        let exponent = if core::mem::size_of::<T>() == core::mem::size_of::<f64>() {
            let mut max = 0.0_f64;
            for &x in data {
                let x = x.to_f64().abs();
                if x.is_finite() {
                    max = max.max(x);
                }
            }
            <f64 as FloatElement>::binary_exponent(max)
                .unwrap_or(0)
                .clamp(-1022, 1022)
        } else {
            0
        };
        let factor = <f64 as FloatElement>::scale_binary(1.0, -exponent);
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
        Self { exponent, sum }
    }

    pub(crate) fn norm_sq<T: FloatElement>(&self) -> T {
        T::from_f64(<f64 as FloatElement>::scale_binary(
            self.sum,
            2 * self.exponent,
        ))
    }

    pub(crate) fn norm<T: FloatElement>(&self) -> T {
        T::from_f64(<f64 as FloatElement>::scale_binary(
            <f64 as Scalar>::sqrt(self.sum),
            self.exponent,
        ))
    }

    pub(crate) fn is_zero(&self) -> bool {
        self.sum == 0.0
    }

    pub(crate) fn normalization_factors(&self) -> (f64, f64) {
        (
            <f64 as FloatElement>::scale_binary(1.0, -self.exponent),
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
