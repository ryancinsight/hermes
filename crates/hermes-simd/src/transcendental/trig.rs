// Adapted from rust-lang/libm 0.2.16, FreeBSD msun k_sin, k_cos,
// k_sinf, k_cosf and e_rem_pio2. See LIBM-LICENSE.txt.
// Conversion to float by Ian Lance Taylor, Cygnus Support, ian@cygnus.com.
// Debugged and optimized by Bruce D. Evans.
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
// Developed at SunSoft and SunPro, Sun Microsystems, Inc. businesses.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.

use super::{load, FloatElement, Operation, Simd, SimdArch, SimdKernel, Vector};

// Match libm's quadrant boundaries for the first turn. Exclude tiny inputs,
// close cancellation at multiples of pi/2, infinities and all larger turns.
// Those lanes use the reference's full argument reduction.
const FALLBACK: u8 = 5;

#[inline(always)]
fn quadrant64(x: f64) -> u8 {
    let h = (x.abs().to_bits() >> 32) as u32;
    match h {
        0x3ff9_21fb | 0x4009_21fb | 0x4012_d97c | 0x4019_21fb => FALLBACK,
        0x3e50_0000..=0x3fe9_21fb => 0,
        0x3fe9_21fc..=0x4002_d97c => 1,
        0x4002_d97d..=0x400f_6a7a => 2,
        0x400f_6a7b..=0x4015_fdbc => 3,
        0x4015_fdbd..=0x401c_463b => 4,
        _ => FALLBACK,
    }
}
#[inline(always)]
fn quadrant32(x: f32) -> u8 {
    match x.abs().to_bits() {
        0x3980_0000..=0x3f49_0fda => 0,
        0x3f49_0fdb..=0x4016_cbe3 => 1,
        0x4016_cbe4..=0x407b_53d1 => 2,
        0x407b_53d2..=0x40af_eddf => 3,
        0x40af_ede0..=0x40e2_31d5 => 4,
        _ => FALLBACK,
    }
}

#[inline(always)]
fn kernel64<A: SimdArch + SimdKernel<f64>>(
    s: Simd<f64, A>,
    a: Vector<f64, A>,
    n: Vector<f64, A>,
) -> (Vector<f64, A>, Vector<f64, A>) {
    let c = |b| s.splat(f64::from_bits(b));
    let r = a - n * c(0x3ff9_21fb_5440_0000);
    let t = n * c(0x3dd0_b461_1a62_6331);
    let x = r - t;
    let y = (r - x) - t;
    let z = x * x;
    let w = z * z;
    let half = s.splat(0.5);
    let one = s.splat(1.);
    let p = c(0x3f81_1111_1110_f8a6)
        + z * (c(0xbf2a_01a0_19c1_61d5) + z * c(0x3ec7_1de3_57b1_fe7d))
        + z * w * (c(0xbe5a_e5e6_8a2b_9ceb) + z * c(0x3de5_d93a_5acf_d57c));
    let v = z * x;
    let first = c(0xbfc5_5555_5555_5549);
    let direct = x + v * (first + z * p);
    let reduced = x - ((z * (half * y - v * p) - y) - v * first);
    let sin = n.cmp_eq_mask(s.zero()).select(direct, reduced);
    let p = z
        * (c(0x3fa5_5555_5555_554c)
            + z * (c(0xbf56_c16c_16c1_5177) + z * c(0x3efa_01a0_19cb_1590)))
        + w * w
            * (c(0xbe92_7e4f_809c_52ad)
                + z * (c(0x3e21_ee9e_bdb4_b1c4) + z * c(0xbda8_fae9_be88_38d4)));
    let h = half * z;
    let base = one - h;
    (sin, base + (((one - base) - h) + (z * p - x * y)))
}

// The f32 reference evaluates both polynomials in binary64, including
// argument reduction. Narrow once after applying quadrant signs.
#[inline(always)]
fn kernel32<A: SimdArch + SimdKernel<f64>>(
    s: Simd<f64, A>,
    a: Vector<f64, A>,
    n: Vector<f64, A>,
) -> (Vector<f64, A>, Vector<f64, A>) {
    let c = |b| s.splat(f64::from_bits(b));
    let x = a - n * s.splat(core::f64::consts::FRAC_PI_2);
    let z = x * x;
    let w = z * z;
    let v = z * x;
    let sin = (x + v * (c(0xbfc5_5555_54cb_ac77) + z * c(0x3f81_1110_896e_fbb2)))
        + v * w * (c(0xbf2a_00f9_e2ca_e774) + z * c(0x3ec6_cd87_8c3b_46a7));
    let cos = ((s.splat(1.) + z * c(0xbfdf_ffff_fd0c_5e81)) + w * c(0x3fa5_5553_e105_3a42))
        + (w * z) * (c(0xbf56_c087_e80f_1e27) + z * c(0x3ef9_9342_e0ee_5069));
    (sin, cos)
}

macro_rules! circular {
    ($module:ident,$t:ty,$quadrant:ident,$kernel:ident) => {
        pub(super) mod $module {
            use super::*;
            type T = $t;

            #[inline(always)]
            fn reference(x: T) -> (T, T) {
                if !x.is_finite() {
                    (T::NAN, T::NAN)
                } else {
                    (FloatElement::sin(x), FloatElement::cos(x))
                }
            }

            #[inline(always)]
            pub(crate) fn run<A: SimdArch + SimdKernel<f64>, const D: usize>(
                s: Simd<f64, A>,
                input: &[T],
                out: &mut [T],
                mut op: Operation<'_, T>,
            ) {
                let mut emit = |i: usize, (sin, cos): (T, T)| match &mut op {
                    Operation::Both(c) => {
                        out[i] = sin;
                        c[i] = cos;
                    }
                    Operation::Cos => out[i] = cos,
                    _ => out[i] = sin,
                };
                let (blocks, tail) = input.as_chunks::<D>();
                for (b, block) in blocks.iter().enumerate() {
                    let q = block.map($quadrant);
                    // Keep quadrant selection in registers. Substitute zero
                    // for repair lanes before the polynomial to avoid overflow.
                    let angle = load(s, &block.map(f64::from));
                    let n = load(s, &q.map(f64::from));
                    let valid = n.cmp_lt_mask(s.splat(f64::from(FALLBACK)));
                    let (sv, cv) = $kernel(s, valid.select(angle.abs(), s.zero()), n);
                    let one = n.cmp_eq_mask(s.splat(1.));
                    let two = n.cmp_eq_mask(s.splat(2.));
                    let three = n.cmp_eq_mask(s.splat(3.));
                    let swap = one | three;
                    let u = swap.select(cv, sv);
                    let v = swap.select(sv, cv);
                    let u = (two | three).select(-u, u);
                    let ss = angle.cmp_lt_mask(s.zero()).select(-u, u).to_array::<D>();
                    let cc = (one | two).select(-v, v).to_array::<D>();
                    for i in 0..D {
                        let result = if q[i] == FALLBACK {
                            reference(block[i])
                        } else {
                            (ss[i] as T, cc[i] as T)
                        };
                        emit(b * D + i, result);
                    }
                }
                for (i, &x) in tail.iter().enumerate() {
                    emit(blocks.len() * D + i, reference(x));
                }
            }
        }
    };
}
circular!(single, f32, quadrant32, kernel32);
circular!(double, f64, quadrant64, kernel64);
