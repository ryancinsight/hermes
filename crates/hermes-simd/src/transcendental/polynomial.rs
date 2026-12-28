// Order and coefficient sets adapted from rust-lang/libm 0.2.16
// (FreeBSD msun e_log, e_logf, e_exp and e_expf). See LIBM-LICENSE.txt.
// Conversion to float by Ian Lance Taylor, Cygnus Support, ian@cygnus.com.
// Copyright (C) 1993, 2004 by Sun Microsystems, Inc. All rights reserved.
// Developed at SunSoft and SunPro, Sun Microsystems, Inc. businesses.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.

use super::{load, FloatElement, Simd, SimdArch, SimdKernel};

// All finite normal inputs reduce to [sqrt(1/2),sqrt(2)]. Split the
// exponent before evaluating the odd and even parts of the log series.
// For exp, limit reconstruction to normal powers of two. Rare lanes and
// incomplete registers take the same reference path as the scalar backend.
macro_rules! kernels {
    ($real:ident,$uint:ty,$bias:expr,$base:expr,$limit:expr,$half:expr,$three:expr,$tiny:expr) => {
        type T = $real;
        const SHIFT: u32 = T::MANTISSA_DIGITS - 1;

        #[inline(always)]
        fn clean(x: T) -> T {
            if x.is_nan() {
                T::NAN
            } else {
                x
            }
        }

        #[inline(always)]
        pub(crate) fn log<A: SimdArch + SimdKernel<T>, const N: usize>(
            s: Simd<T, A>,
            xs: &[T],
            out: &mut [T],
        ) {
            let (blocks, tail) = xs.as_chunks::<N>();
            let (dst, end) = out.as_chunks_mut::<N>();
            let one = s.splat(1.);
            for (block, ys) in blocks.iter().zip(dst) {
                let mut m = [0.; N];
                let mut k = [0.; N];
                let mut repair = false;
                for i in 0..N {
                    let x = block[i];
                    let good = x.is_normal() && x > 0.;
                    repair |= !good;
                    let bits = if good {
                        x.to_bits()
                    } else {
                        (1.0 as T).to_bits()
                    };
                    let t = bits + (((1.0 as T).to_bits()) - $base);
                    m[i] = T::from_bits((t & ((1 << SHIFT) - 1)) + $base);
                    k[i] = T::from(((t >> SHIFT) as i32 - $bias) as i16);
                }
                let f = load(s, &m) - one;
                let dk = load(s, &k);
                let h = s.splat(0.5) * f * f;
                let r = f / (s.splat(2.) + f);
                let z = r * r;
                let w = z * z;
                let even = w * (s.splat(L[1]) + w * (s.splat(L[3]) + w * s.splat(L[5])));
                let odd = z
                    * (s.splat(L[0])
                        + w * (s.splat(L[2]) + w * (s.splat(L[4]) + w * s.splat(L[6]))));
                *ys = (r * (h + (odd + even)) + dk * s.splat(LO) - h + f + dk * s.splat(HI))
                    .to_array();
                if repair {
                    for (&x, y) in block.iter().zip(ys) {
                        if !(x.is_normal() && x > 0.) {
                            *y = clean(FloatElement::ln(x));
                        }
                    }
                }
            }
            for (&x, y) in tail.iter().zip(end) {
                *y = clean(FloatElement::ln(x));
            }
        }

        #[inline(always)]
        pub(crate) fn exp<A: SimdArch + SimdKernel<T>, const N: usize>(
            s: Simd<T, A>,
            xs: &[T],
            out: &mut [T],
        ) {
            let (blocks, tail) = xs.as_chunks::<N>();
            let (dst, end) = out.as_chunks_mut::<N>();
            for (block, ys) in blocks.iter().zip(dst) {
                let mut reduced = *block;
                let mut shifts = [0.; N];
                let mut scales = [1.; N];
                let mut repair = false;
                for i in 0..N {
                    let x = block[i];
                    let a = x.abs().to_bits();
                    if !(($tiny..=$limit).contains(&a)) {
                        repair = true;
                        reduced[i] = 0.;
                        continue;
                    }
                    // Exact thresholds (including libm's high-word comparisons).
                    let n = if a < $half {
                        0
                    } else if a < $three {
                        if x < 0. {
                            -1
                        } else {
                            1
                        }
                    } else {
                        (x * core::$real::consts::LOG2_E + if x < 0. { -0.5 } else { 0.5 }) as i32
                    };
                    shifts[i] = T::from(n as i16);
                    scales[i] = T::from_bits(((n + $bias) as $uint) << SHIFT);
                }
                let k = load(s, &shifts);
                let hi = load(s, &reduced) - k * s.splat(EXP_HI);
                let lo = k * s.splat(EXP_LO);
                let x = hi - lo;
                let z = x * x;
                let p = s.splat(P[0])
                    + z * (s.splat(P[1])
                        + z * (s.splat(P[2]) + z * (s.splat(P[3]) + z * s.splat(P[4]))));
                let c = x - z * p;
                *ys = ((s.splat(1.) + (x * c / (s.splat(2.) - c) - lo + hi)) * load(s, &scales))
                    .to_array();
                if repair {
                    for (&x, y) in block.iter().zip(ys) {
                        if !(($tiny..=$limit).contains(&x.abs().to_bits())) {
                            *y = clean(FloatElement::exp(x));
                        }
                    }
                }
            }
            for (&x, y) in tail.iter().zip(end) {
                *y = clean(FloatElement::exp(x));
            }
        }
    };
}

pub(super) mod single {
    use super::{load, FloatElement, Simd, SimdArch, SimdKernel};
    kernels!(
        f32,
        u32,
        127,
        0x3f35_04f3,
        80_f32.to_bits(),
        0x3eb1_7219,
        0x3f85_1593,
        0x3900_0001
    );
    const HI: T = T::from_bits(0x3f31_7180);
    const LO: T = T::from_bits(0x3717_f7d1);
    const EXP_HI: T = T::from_bits(0x3f31_7200);
    const EXP_LO: T = T::from_bits(0x35bf_be8e);
    const L: [T; 7] = [
        0.666_666_6,
        0.400_009_72,
        0.284_987_87,
        0.242_790_79,
        0.,
        0.,
        0.,
    ];
    const P: [T; 5] = [
        T::from_bits(0x3e2a_aa8f),
        T::from_bits(0xbb35_5215),
        0.,
        0.,
        0.,
    ];
}

pub(super) mod double {
    use super::{load, FloatElement, Simd, SimdArch, SimdKernel};
    kernels!(
        f64,
        u64,
        1023,
        0x3fe6_a09e_0000_0000,
        700_f64.to_bits(),
        0x3fd6_2e43_0000_0000,
        0x3ff0_a2b2_0000_0000,
        0x3e30_0001_0000_0000
    );
    const HI: T = T::from_bits(0x3fe6_2e42_fee0_0000);
    const LO: T = T::from_bits(0x3dea_39ef_3579_3c76);
    const EXP_HI: T = HI;
    const EXP_LO: T = LO;
    const L: [T; 7] = [
        T::from_bits(0x3fe5_5555_5555_5593),
        T::from_bits(0x3fd9_9999_9997_fa04),
        T::from_bits(0x3fd2_4924_9422_9359),
        T::from_bits(0x3fcc_71c5_1d8e_78af),
        T::from_bits(0x3fc7_4664_96cb_03de),
        T::from_bits(0x3fc3_9a09_d078_c69f),
        T::from_bits(0x3fc2_f112_df3e_5244),
    ];
    const P: [T; 5] = [
        T::from_bits(0x3fc5_5555_5555_553e),
        T::from_bits(0xbf66_c16c_16be_bd93),
        T::from_bits(0x3f11_566a_af25_de2c),
        T::from_bits(0xbebb_bd41_c5d2_6bf1),
        T::from_bits(0x3e66_3769_72be_a4d0),
    ];
}
