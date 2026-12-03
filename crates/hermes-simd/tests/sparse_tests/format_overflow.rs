use super::*;

const MAX: i32 = i32::MAX;
const MIN: i32 = i32::MIN;
const ADD: &str = "attempt to add with overflow";
const MUL: &str = "attempt to multiply with overflow";

fn near_half_max(overflows: bool) -> i32 {
    MAX / 2 + i32::from(overflows)
}

fn near_max(overflows: bool) -> i32 {
    MAX - i32::from(!overflows)
}

fn element<T: SimdScalar>(value: i32) -> T {
    let value = i64::from(value);
    if value < 0 {
        exact_element::<T>(value + 1) - T::ONE
    } else {
        exact_element(value)
    }
}

// Each case first evaluates an exact control, then makes one operation
// overflow. Both the panic site and the result with overflow checks off matter.
fn witness<T: SimdScalar>(
    site: &str,
    exact: i32,
    wrapped: i32,
    panic_message: Option<&str>,
    traps: bool,
    evaluate: impl Fn(bool) -> T,
) {
    assert_eq!(evaluate(false), element(exact), "{site}: control");
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| evaluate(true)));
    match (panic_message.filter(|_| traps), result) {
        (Some(want), Err(got)) => assert_eq!(got.downcast_ref::<&str>(), Some(&want), "{site}"),
        (None, Ok(value)) => assert_eq!(value, element(wrapped), "{site}: wrapping result"),
        (Some(_), Ok(value)) => panic!("{site}: expected a panic, got {value:?}"),
        (None, Err(_)) => panic!("{site}: unexpected panic"),
    }
}

fn sellp<T, const C: usize>(row: &[i32], multiplier: i32, initial: i32, nrows: usize) -> T
where
    T: SimdScalar,
    Scalar: SimdKernel<T> + SimdStorage<T>,
{
    let mut values = [T::ZERO; 20];
    for (i, &value) in row.iter().enumerate() {
        values[i * C] = element(value);
    }
    let len = row.len() * C;
    let offsets = [
        0,
        i32::try_from(len).expect("invariant: fixture length fits i32"),
    ];
    let counts = [i32::try_from(row.len()).expect("invariant: fixture count fits i32")];
    let indices = [0; 20];
    let data = validated(SellPData::<T, C>::new(
        &values[..len],
        &indices[..len],
        &offsets[..],
        &counts[..],
        nrows,
        1,
    ));
    let mut y = [T::ZERO; 4];
    y[0] = element(initial);
    SparseView::<T, Validated<SellP<C>>, Scalar>::from_validated_sellp(data)
        .spmv(&[element(multiplier)], &mut y[..nrows]);
    y[0]
}

fn check_sellp<T>(traps: bool)
where
    T: SimdScalar,
    Scalar: SimdKernel<T> + SimdStorage<T>,
{
    witness(
        "SELL-p scalar product",
        MAX - 1,
        MIN,
        Some(MUL),
        traps,
        |o| sellp::<T, 1>(&[near_half_max(o)], 2, 0, 1),
    );
    witness("SELL-p scalar sum", MAX, MIN, Some(ADD), traps, |o| {
        sellp::<T, 1>(&[near_max(o), 1], 1, 0, 1)
    });
    witness(
        "SELL-p scalar destination",
        MAX,
        MIN,
        Some(ADD),
        traps,
        |o| sellp::<T, 1>(&[1], 1, near_max(o), 1),
    );
    witness("SELL-p lane product", MAX - 1, MIN, None, traps, |o| {
        sellp::<T, 4>(&[near_half_max(o)], 2, 0, 4)
    });
    witness("SELL-p lane accumulation", MAX, MIN, None, traps, |o| {
        sellp::<T, 4>(&[near_max(o), 0, 0, 0, 1], 1, 0, 4)
    });
    for (site, left, right) in [
        ("SELL-p left combine", 0, 1),
        ("SELL-p right combine", 2, 3),
        ("SELL-p final combine", 0, 2),
    ] {
        witness(site, MAX, MIN, Some(ADD), traps, |o| {
            let mut row = [0; 4];
            row[left] = near_max(o);
            row[right] = 1;
            sellp::<T, 4>(&row, 1, 0, 4)
        });
    }
    for (site, rows) in [
        ("SELL-p vector destination", 4),
        ("SELL-p partial destination", 1),
    ] {
        witness(site, MAX, MIN, Some(ADD), traps, |o| {
            sellp::<T, 4>(&[1], 1, near_max(o), rows)
        });
    }
}

fn blocked<T, const BN: usize>(values: [i32; BN], multiplier: i32, initial: i32) -> T
where
    T: SimdScalar,
    Scalar: SimdKernel<T> + SimdStorage<T>,
{
    let values = values.map(element::<T>);
    let data = validated(BlockedCooData::<T, 1, BN>::new(
        &values[..],
        &[0][..],
        &[0][..],
        1,
        1,
        BN,
    ));
    let mut y = [element(initial)];
    SparseView::<T, Validated<BlockedCoo<1, BN>>, Scalar>::from_validated_blocked_coo(data)
        .spmv(&[element(multiplier); BN], &mut y);
    y[0]
}

fn check_blocked<T>(traps: bool)
where
    T: SimdScalar,
    Scalar: SimdKernel<T> + SimdStorage<T>,
{
    witness("BCOO scalar product", MAX - 1, MIN, Some(MUL), traps, |o| {
        blocked::<T, 1>([near_half_max(o)], 2, 0)
    });
    witness("BCOO scalar sum", MAX, MIN, Some(ADD), traps, |o| {
        blocked::<T, 2>([near_max(o), 1], 1, 0)
    });
    witness("BCOO scalar destination", MAX, MIN, Some(ADD), traps, |o| {
        blocked::<T, 1>([1], 1, near_max(o))
    });
    witness(
        "BCOO one-vector product",
        MAX - 1,
        MIN,
        Some(MUL),
        traps,
        |o| blocked::<T, 4>([near_half_max(o), 0, 0, 0], 2, 0),
    );
    witness(
        "BCOO one-vector reduction",
        MAX,
        MIN,
        Some(ADD),
        traps,
        |o| blocked::<T, 4>([near_max(o), 1, 0, 0], 1, 0),
    );
    witness(
        "BCOO one-vector destination",
        MAX,
        MIN,
        Some(ADD),
        traps,
        |o| blocked::<T, 4>([1, 0, 0, 0], 1, near_max(o)),
    );
    witness(
        "BCOO two-vector high product",
        MAX - 1,
        MIN,
        Some(MUL),
        traps,
        |o| blocked::<T, 8>([0, 0, 0, 0, near_half_max(o), 0, 0, 0], 2, 0),
    );
    witness(
        "BCOO two-vector low product",
        MAX - 1,
        MIN,
        Some(MUL),
        traps,
        |o| blocked::<T, 8>([near_half_max(o), 0, 0, 0, 0, 0, 0, 0], 2, 0),
    );
    witness("BCOO two-vector combine", MAX, MIN, Some(ADD), traps, |o| {
        blocked::<T, 8>([near_max(o), 0, 0, 0, 1, 0, 0, 0], 1, 0)
    });
    witness(
        "BCOO two-vector reduction",
        MAX,
        MIN,
        Some(ADD),
        traps,
        |o| blocked::<T, 8>([near_max(o), 1, 0, 0, 0, 0, 0, 0], 1, 0),
    );
    witness(
        "BCOO two-vector destination",
        MAX,
        MIN,
        Some(ADD),
        traps,
        |o| blocked::<T, 8>([1, 0, 0, 0, 0, 0, 0, 0], 1, near_max(o)),
    );
}

fn dense<T, const N: usize>(values: [i32; N], multiplier: i32, initial: i32) -> T
where
    T: SimdScalar,
    Scalar: SimdKernel<T> + SimdStorage<T>,
{
    let values = values.map(element::<T>);
    let mask = PackedMask::from_bools(&[true; N]);
    let data = DenseWithMaskData::new(&values[..], mask.as_view(), 1, N);
    let mut y = [element(initial)];
    SparseView::<T, DenseWithMask, Scalar>::from_dense_with_mask(data)
        .spmv(&[element(multiplier); N], &mut y);
    y[0]
}

fn check_dense<T>(traps: bool)
where
    T: SimdScalar,
    Scalar: SimdKernel<T> + SimdStorage<T>,
{
    witness(
        "masked dense short product",
        MAX - 1,
        MIN,
        Some(MUL),
        traps,
        |o| dense::<T, 1>([near_half_max(o)], 2, 0),
    );
    witness(
        "masked dense short destination",
        MAX,
        MIN,
        Some(ADD),
        traps,
        |o| dense::<T, 1>([1], 1, near_max(o)),
    );
    witness(
        "masked dense lane product",
        MAX - 1,
        MIN,
        None,
        traps,
        |o| dense::<T, 4>([near_half_max(o), 0, 0, 0], 2, 0),
    );
    witness(
        "masked dense lane accumulation",
        MAX,
        MIN,
        None,
        traps,
        |o| {
            let mut row = [0; 20];
            row[0] = near_max(o);
            row[16] = 1;
            dense::<T, 20>(row, 1, 0)
        },
    );
    for (site, left, right) in [
        ("masked dense left combine", 0, 4),
        ("masked dense right combine", 8, 12),
        ("masked dense final combine", 0, 8),
    ] {
        witness(site, MAX, MIN, Some(ADD), traps, |o| {
            let mut row = [0; 16];
            row[left] = near_max(o);
            row[right] = 1;
            dense::<T, 16>(row, 1, 0)
        });
    }
    witness(
        "masked dense full reduction",
        MAX,
        MIN,
        Some(ADD),
        traps,
        |o| dense::<T, 4>([near_max(o), 1, 0, 0], 1, 0),
    );
    witness(
        "masked dense vector destination",
        MAX,
        MIN,
        Some(ADD),
        traps,
        |o| dense::<T, 4>([1, 0, 0, 0], 1, near_max(o)),
    );
}

fn check_dense_tails<T>(traps: bool)
where
    T: SimdScalar,
    Scalar: SimdKernel<T> + SimdStorage<T>,
{
    witness(
        "masked dense scalar tail product",
        MAX - 1,
        MIN,
        Some(MUL),
        traps,
        |o| dense::<T, 5>([0, 0, 0, 0, near_half_max(o)], 2, 0),
    );
    witness(
        "masked dense scalar tail sum",
        MAX,
        MIN,
        Some(ADD),
        traps,
        |o| dense::<T, 5>([near_max(o), 0, 0, 0, 1], 1, 0),
    );
    witness(
        "masked dense vector tail product",
        MAX - 1,
        MIN,
        None,
        traps,
        |o| dense::<T, 2>([near_half_max(o), 0], 2, 0),
    );
    witness(
        "masked dense vector tail reduction",
        MAX,
        MIN,
        Some(ADD),
        traps,
        |o| dense::<T, 2>([near_max(o), 1], 1, 0),
    );
    witness(
        "masked dense vector tail sum",
        MAX,
        MIN,
        Some(ADD),
        traps,
        |o| dense::<T, 6>([near_max(o), 0, 0, 0, 1, 0], 1, 0),
    );
}

#[test]
fn sellp_integer_overflow_contract() {
    check_sellp::<i32>(overflow_checks_enabled());
    check_sellp::<I32>(false);
}

#[test]
fn blocked_coo_integer_overflow_contract() {
    check_blocked::<i32>(overflow_checks_enabled());
    check_blocked::<I32>(false);
}

#[test]
fn dense_masked_integer_overflow_contract() {
    let traps = overflow_checks_enabled();
    check_dense::<i32>(traps);
    check_dense::<I32>(false);
    check_dense_tails::<i32>(traps);
    check_dense_tails::<I32>(false);
    witness(
        "masked dense short sum (i8)",
        127,
        -128,
        Some(ADD),
        traps,
        |o| {
            // Scalar i8 has 16 lanes, so this two-entry row takes the short path.
            dense::<i8, 2>([126 + i32::from(o), 1], 1, 0)
        },
    );
}
