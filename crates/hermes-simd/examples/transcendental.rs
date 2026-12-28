//! CSV rows give target, round, operation, lane count and total nanoseconds.
//! Methods 0–4 are log, exp, paired sine/cosine, squares and mixed powers.
//! Discard rounds 0 and 1. The timed region includes output writes.
use hermes_simd::{dispatch_view_to, TargetId, Unaligned};
use std::{hint::black_box, time::Instant};

fn main() {
    let n = 262_147;
    let mut bits = 732_591_275_u64;
    let u: Vec<f64> = (0..n)
        .map(|_| {
            bits = bits.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            ((bits >> 11) as f64 + 0.5) / 9_007_199_254_740_992.
        })
        .collect();
    let angles: Vec<_> = u.iter().map(|x| x * std::f64::consts::TAU).collect();
    let mut y = vec![0.; n];
    let mut z = vec![0.; n];
    for target in TargetId::supported_on_host() {
        let v = dispatch_view_to::<f64, Unaligned>(target, &u).unwrap();
        let a = dispatch_view_to::<f64, Unaligned>(target, &angles).unwrap();
        let powers = vec![2.; n];
        for i in 0..13 {
            for j in 0..5 {
                let method = (j + i) % 5;
                let start = Instant::now();
                match method {
                    0 => v.ln_into(black_box(&mut y)),
                    1 => v.exp_into(black_box(&mut y)),
                    2 => a.sin_cos_into(black_box(&mut y), black_box(&mut z)),
                    3 => v.pow_into(black_box(&powers), black_box(&mut y)),
                    _ => v.pow_into(black_box(&angles), black_box(&mut y)),
                }
                .unwrap();
                black_box((&y, &z));
                let elapsed = start.elapsed().as_nanos();
                println!("{target:?},{i},{method},{n},{elapsed}");
            }
        }
    }
}
