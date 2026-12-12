//! Resolve ambiguous range boundaries without changing the ordinary SIMD reduction.
//!
//! A block can lose low bits before compensation sees it. Near overflow,
//! truncating one such bit can change the category of the answer. Re-read
//! just these rows, summing exact squares in units of (2^-1074)^2. A finite
//! binary64 magnitude in these units is below 2^2098. Even 2^64 squares
//! need only 4260 bits. Smaller IEEE formats embed exactly in binary64.
//! This fixed stack accumulator is independent of lane and block order.
use crate::scalar::FloatElement;

const WORDS: usize = (2usize * 2098 + 64).div_ceil(64);
const HIDDEN: u64 = 1 << 52;

struct Squares([u64; WORDS]);

impl Squares {
    fn add(&mut self, x: f64) {
        // x = significand * 2^(shift - 1074), including subnormals.
        let bits = x.abs().to_bits();
        let biased = (bits >> 52) as usize;
        let significand = (bits & (HIDDEN - 1)) | if biased == 0 { 0 } else { HIDDEN };
        let square = u128::from(significand).pow(2);
        let shift = 2 * biased.saturating_sub(1);
        let offset = shift % 64;
        let mut index = shift / 64;
        // First add the low word. The rest fits in 106 bits, including carry.
        let (low, carry) = self.0[index].overflowing_add((square << offset) as u64);
        self.0[index] = low;
        let mut rest = (square >> (64 - offset)) + u128::from(carry);
        while rest != 0 {
            index += 1;
            rest += u128::from(self.0[index]);
            self.0[index] = rest as u64;
            rest >>= 64;
        }
    }

    fn round<T: FloatElement, const SQUARED: bool>(&self) -> T {
        let i = self
            .0
            .iter()
            .rposition(|&x| x != 0)
            .expect("positive boundary norm");
        let top = 64 * i + self.0[i].ilog2() as usize;
        // Exponents count units of 2^-1074. Squared inputs use units
        // of 2^-2148. Retain the fixed 2^-1074 spacing below MIN_POSITIVE.
        let (exponent, shift) = if SQUARED {
            if top < 1073 {
                return T::ZERO;
            }
            let leading = top.max(1074 + 52);
            (leading - 1074, leading - 53)
        } else {
            let leading = top / 2;
            (leading, 2 * (leading - 53))
        };
        if exponent >= 2098 {
            return T::INFINITY;
        }
        // Keep a significand and one round bit. For the norm, read
        // 107 or 108 bits before the integer root because
        // floor(sqrt(floor(x))) = floor(sqrt(x)).
        let (word, offset) = (shift / 64, shift % 64);
        let mut high = 0u128;
        for &limb in self.0[word + 1..=i].iter().rev() {
            high = (high << 64) | u128::from(limb);
        }
        high = (high << (64 - offset)) | u128::from(self.0[word] >> offset);
        let retained = if SQUARED { high } else { high.isqrt() };
        let tail = (!SQUARED && retained * retained != high)
            || self.0[word] & ((1u64 << offset) - 1) != 0
            || self.0[..word].iter().any(|&x| x != 0);
        let mut significand = (retained >> 1) as u64;
        if T::BYTE_WIDTH == 8 {
            // Nearest, ties to even. Carry out of the significand advances
            // the exponent, including MAX rounding up to positive infinity.
            significand += u64::from(retained & 1 != 0 && (tail || significand & 1 != 0));
        } else {
            // Round to odd before narrowing so a midpoint cannot be created
            // or destroyed by an intermediate binary64 rounding.
            significand |= u64::from(retained & 1 != 0 || tail);
        }
        // The hidden bit adds one to the biased exponent. A subnormal
        // lacks that bit and therefore keeps exponent field zero.
        let bits = (((exponent - 52) as u64) << 52) + significand;
        T::from_f64(f64::from_bits(bits))
    }
}

#[cold]
#[inline(never)]
pub(super) fn finish<T: FloatElement, const SQUARED: bool>(data: &[T]) -> T {
    let mut squares = Squares([0; WORDS]);
    for &x in data {
        squares.add(x.to_f64());
    }
    squares.round::<T, SQUARED>()
}
