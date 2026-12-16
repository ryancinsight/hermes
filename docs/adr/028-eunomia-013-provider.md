# 028 — Hermes adopts the Eunomia 0.13 provider

## Status

Accepted (2026-12-14)

## Context

Hermes exposes Eunomia scalar types, kernel bounds and re-exports, so a
Eunomia minor is a Hermes minor (see [ADR 027](027-eunomia-012-provider.md)).
Eunomia 0.13.0 is published. Mnemosyne Memory 0.11.0 and Arena 0.8.0
require it, so the allocator edge moves with it.

Eunomia 0.13 changes two integer contracts that Hermes inherits on every
backend. `I8`, `I16` and `I32` `/` panics on a zero divisor, and signed
`abs(MIN)` saturates to `MAX`. Integer lanes are lane-emulated through
`BackendKernel`'s defaults, which call Eunomia's operators.

The generic `zip_into` and `transform_in_place` tails apply the operation
to a full register built by zero-filled partial loads. A `Div` tail with
nonzero live divisors divided zero padding, which panics under 0.13.

## Decision

Move the four library crates to 0.12.0 and require Eunomia `0.13.0`.
Raise the Mnemosyne Git requirement to `0.11.0`. Keep the procedural
macro package on 0.9.0.

Fill inactive tail lanes with `ONE`. Every lane-wise operation is defined
on `ONE`. The masked store discards those lanes, so live results are
unchanged and the tail stays on the vector path. Do not restore a zero
quotient in Hermes. Eunomia's panic matches the primitive integers.

## Verification

Regression tests divide `I8`, `I16` and `I32` slices with partial tails
through `elementwise_div`, `zip_into` and `transform_in_place`. Another
test pins saturating `abs_max` and `abs_sum` across tail sizes. The
workspace passes the all-feature, default and no-default tests, all-target
Clippy, docs and the aarch64 checks. Publication still requires exact-head
CI, SemVer review and registry receipts.
