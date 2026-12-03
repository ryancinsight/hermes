use hermes_simd::{
    spmv_scaled_csr, Csr, CsrData, Scalar, SimdArch, SimdKernel, SimdOps, SimdStorage,
    SparseScaledSpMv, SparseView, Validated, ValidatedData,
};

use super::{exact_element, validated};

const MAX_ROW_LENGTH: usize = 259;
const ROW_LENGTHS: [usize; 21] = [
    0,
    1,
    2,
    3,
    4,
    5,
    7,
    8,
    9,
    15,
    16,
    17,
    31,
    32,
    33,
    63,
    64,
    65,
    85,
    129,
    MAX_ROW_LENGTH,
];
const ALPHA_NUMERATOR: i64 = 11;
const INITIAL_NUMERATOR: i64 = -9;
const UPDATE_SHIFT: u32 = 3;

struct Fixture<T> {
    values: [T; MAX_ROW_LENGTH],
    columns: [i32; MAX_ROW_LENGTH],
    input: [T; 3],
    products: [i128; MAX_ROW_LENGTH],
    alpha: T,
    initial: T,
    input_shift: u32,
}

impl<T: SimdOps + Into<f64>> Fixture<T> {
    fn new(input_shift: u32) -> Self {
        let unit = 1_i64 << input_shift;
        let input_numerators = [unit + 1, unit - 3, -(unit / 2 + 1)];
        // Adjacent entries reuse a column and nearly cancel. Their small
        // residuals retain fractional bits that the kernel can round away.
        let column = |entry: usize| (entry / 2) % input_numerators.len();
        let numerator = |entry: usize| {
            let offset = i64::try_from(2 * entry + 1).expect("invariant: fixture offset fits i64");
            if entry.is_multiple_of(2) {
                unit + offset
            } else {
                -(unit + offset)
            }
        };
        let dyadic = |value, shift| exact_element::<T>(value) / exact_element::<T>(1_i64 << shift);
        Self {
            values: core::array::from_fn(|i| dyadic(numerator(i), input_shift)),
            columns: core::array::from_fn(|i| {
                i32::try_from(column(i)).expect("invariant: fixture has three columns")
            }),
            input: input_numerators.map(|n| dyadic(n, input_shift)),
            products: core::array::from_fn(|i| {
                i128::from(numerator(i)) * i128::from(input_numerators[column(i)])
            }),
            alpha: dyadic(ALPHA_NUMERATOR, UPDATE_SHIFT),
            initial: dyadic(INITIAL_NUMERATOR, UPDATE_SHIFT),
            input_shift,
        }
    }

    fn check_backend<Arch>(&self, precision: u32)
    where
        Arch: SimdArch + SimdKernel<T> + SimdStorage<T>,
    {
        if Arch::is_runtime_supported() {
            self.check(
                precision,
                Arch::NAME,
                &[Arch::LANE_COUNT],
                |data, alpha, x, y| {
                    SparseView::<T, Validated<Csr>, Arch>::from_validated_csr(data)
                        .spmv_scaled(alpha, x, y);
                },
            );
        }
    }

    fn check(
        &self,
        precision: u32,
        backend: &str,
        widths: &[usize],
        execute: impl Fn(ValidatedData<CsrData<'_, T>>, T, &[T], &mut [T]),
    ) {
        let denominator = 1_u128 << precision;
        let initial = i128::from(INITIAL_NUMERATOR) << (2 * self.input_shift);
        let mut observed_rounding = false;
        for n in ROW_LENGTHS {
            let row_ptr = [
                0,
                i32::try_from(n).expect("invariant: fixture row fits i32"),
            ];
            let data = validated(CsrData::new(
                &self.values[..n],
                &self.columns[..n],
                &row_ptr[..],
                1,
                self.input.len(),
            ));
            let mut y = [self.initial];
            execute(data, self.alpha, &self.input, &mut y);

            // Compute the real expression and abs-product sum exactly on a
            // common dyadic grid. The largest fixture product uses fewer
            // than 60 numerator bits, leaving room for the sums and scaling.
            let products = &self.products[..n];
            let exact = initial + i128::from(ALPHA_NUMERATOR) * products.iter().sum::<i128>();
            let magnitude = u128::from(ALPHA_NUMERATOR.unsigned_abs())
                * products.iter().map(|v| v.unsigned_abs()).sum::<u128>();
            let depth = widths
                .iter()
                .map(|&lanes| rounding_depth(n, lanes))
                .max()
                .expect("invariant: at least one lane width qualifies");
            let depth = u128::try_from(depth).expect("invariant: rounding depth fits u128");
            // Ceil each term of u*|y₀| + γₖ*|alpha|*Σ|p| by less than one grid unit.
            let bound = if n == 0 {
                0
            } else {
                initial.unsigned_abs().div_ceil(denominator)
                    + (depth * magnitude).div_ceil(denominator - depth)
            };
            let actual = exact_units(y[0].into(), 2 * self.input_shift + UPDATE_SHIFT);
            let error = actual.abs_diff(exact);
            observed_rounding |= error != 0;
            assert!(
                error <= bound,
                "{backend}, p={precision}, n={n}: error {error} > bound {bound} grid units"
            );
        }
        assert!(
            observed_rounding,
            "{backend}, p={precision}: fixture never rounded"
        );
    }
}

fn rounding_depth(entries: usize, lanes: usize) -> usize {
    if entries < lanes {
        return entries + 3;
    }
    let (blocks, tail) = (entries / lanes, entries % lanes);
    blocks / 4 + 2 + blocks % 4 + (lanes - 1) + tail + 2
}

/// Convert either IEEE result to an exact numerator on the reference grid.
/// Widening f32 to f64 is exact, and every operation on the fixture preserves
/// a multiple of the grid spacing after rounding.
fn exact_units(value: f64, shift: u32) -> i128 {
    if value == 0.0 {
        return 0;
    }
    assert!(value.is_normal(), "fixture produced a nonnormal result");
    let bits = value.to_bits();
    let exponent = i32::try_from((bits >> 52) & 0x7ff).expect("invariant: exponent is 11 bits");
    let shift = i32::try_from(shift).expect("invariant: grid shift fits i32");
    let offset = exponent - 1023 - 52 + shift;
    let significand = i128::from((bits & ((1 << 52) - 1)) | (1 << 52));
    assert!(
        (-52..=74).contains(&offset),
        "result exceeds the fixture grid"
    );
    let integer = if offset < 0 {
        let shift = offset.unsigned_abs();
        let integer = significand >> shift;
        assert_eq!(
            integer << shift,
            significand,
            "result is off the fixture grid"
        );
        integer
    } else {
        significand << offset.unsigned_abs()
    };
    if value.is_sign_negative() {
        -integer
    } else {
        integer
    }
}

#[test]
fn test_spmv_scaled_csr_forward_error_is_within_documented_bound() {
    macro_rules! check_precision {
        ($element:ty, $precision:literal, $input_shift:literal, $widths:expr) => {
            let fixture = Fixture::<$element>::new($input_shift);
            fixture.check_backend::<Scalar>($precision);
            #[cfg(target_arch = "aarch64")]
            fixture.check_backend::<hermes_simd::Neon>($precision);
            #[cfg(target_arch = "x86_64")]
            {
                fixture.check_backend::<hermes_simd::Avx2>($precision);
                fixture.check_backend::<hermes_simd::Avx512>($precision);
            }
            fixture.check($precision, "runtime", $widths, spmv_scaled_csr::<$element>);
        };
    }
    check_precision!(f32, 24, 20, &[4, 8, 16]);
    check_precision!(f64, 53, 28, &[2, 4, 8]);
}
