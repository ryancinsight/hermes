# Backlog — hermes-simd

[Atlas v1 dependency backlog and release checklist](docs/atlas-v1-handoffs.md)


<a id="hermes-stable-qualification"></a>
## HERMES-STABLE-QUALIFICATION — Qualify Hermes through v1.0.0 [patch] — todo
- priority: verification; milestone: M-fused-scaled-spmv; basis: [Hermes main at review](https://github.com/ryancinsight/hermes/tree/897303871b17a22c52560749b13dddffdaa65df0).
- Outcome: qualify the delivered [ADR 026 surface](docs/adr/026-release-scope.md) and its installed consumers. The [release checklist](checklist.md#stable-release-checklist) records execution evidence for each version.
- Baseline: four runtime libraries are published at `0.10.0` from [#307](https://github.com/ryancinsight/hermes/pull/307), and `hermes-simd-macros` is published at `0.9.0`. Main still declares those versions. [#321](https://github.com/ryancinsight/hermes/pull/321) landed the CSR integer overflow contract and site-isolating witnesses. [#324](https://github.com/ryancinsight/hermes/pull/324) landed the complex dispatch/FMA work. Both are inputs to qualification. [CI at the reviewed source](https://github.com/ryancinsight/hermes/actions/runs/46820743144) passed. Sprint checks below require evidence for their own candidates.

### Crate ownership and release order

| Crate | Current version | Subsystem to qualify for v1.0.0 |
| --- | --- | --- |
| `hermes-simd-core` | 0.10.0 | Kernel traits and views, layout and tails, CSR and other sparse formats, integer behavior, COW/allocator and affinity contracts |
| `hermes-simd-intrinsics` | 0.10.0 | Backend probes and fallback, unpacking, x86 and AArch64 dispatch, raw intrinsic preconditions |
| `hermes-simd-types` | 0.10.0 | `PreferredArch`, register/mask aliases, lane counts and Eunomia scalar/re-export identity |
| `hermes-simd` | 0.10.0 | Public dispatch, `SimdOps`, exact-lane entry, scaled CSR, feature forwarding and consumer compatibility |
| `hermes-simd-macros` | 0.9.0 | `runtime_dispatch` and `SparseData` expansion, diagnostics and use from a fresh external crate |
| `hermes-simd-examples` | 0.10.0 workspace | Private member. Exercise `scaled_spmv` and the other examples against the candidate facade. |
| `hermes-simd-benches` | 0.10.0 workspace | Private member. Maintain regression controls, allocation counts and UTC/report ordering fixtures. |

Core and macros are independent normal-dependency roots. Publish in dependency
order: macros and core, intrinsics, types, facade. The private members inherit
the workspace version and supply evidence at each applicable checkpoint.

### Patch sprint ladder

Read each row as a sprint in order. Publish a patch when the accepted diff
requires a release. Evidence-only rows can close on the current version with
the exact revision recorded. Before tagging, reconcile unused target numbers
with the next available patch and keep the sprint results traceable. Split
unfinished work into `0.10.10`, `0.10.11`, and later sprints as needed. A
confirmed compatibility break goes into `0.11.0` with a consumer migration
note and a fresh baseline. Carry remaining gates through `0.11.1` onward,
through `.9+` as needed. Reapply that rule if another minor is justified.

| Target | Crates and sprint outcome | Exit evidence |
| --- | --- | --- |
| **0.10.1** | Core, facade, examples. Re-establish the scaled CSR baseline and triage any dispatch or validation discrepancy. | Replay the four named milestone exits. Assert selected backend and scalar agreement on f32/f64, nonzero initial y, vector-width tails, interior empty rows, zero scale and validation before mutation. Reuse the landed CSR overflow witnesses. |
| **0.10.2** | Core, facade. Close [SpMV doc residuals](#HERMES-SPMV-DOC-RESIDUALS), [scaled doctests](#HERMES-SPMV-SCALED-DOCTESTS) and [forward error](#HERMES-SPMV-ERROR-BOUND). Track the [reduced-precision reduction oracle](#HERMES-F16-REDUCTION-ERROR-ORACLE) separately. | Scaled CSR uses a reduction-aware error bound against a widened or higher-precision reference, with cancellation and ragged rows. Both public doctests execute. The dense dot property has a reviewed error oracle of its own. |
| **0.10.3** | Core, facade. Close [non-CSR integer overflow](#HERMES-SPMV-OTHER-FORMAT-OVERFLOW) and then the [sparse file split](#HERMES-SPLIT-OVERSIZE-SPARSE-FILES). | SELL-p, blocked COO and dense-with-mask each have exact controls and site-specific overflow witnesses with a mutant table. Compare test discovery and retain the three exact milestone test names. |
| **0.10.4** | Intrinsics, types, facade. Resolve [i686 target scope](#HERMES-AVX512-UNPACK-X86-32) and [unpack probe coverage](#HERMES-AVX512-UNPACK-PROBE-COVERAGE). | Exercise Bf4/Bf8/INT4 values against scalar unpacking. Check each std/no-std feature predicate against the callee requirements, with unsupported paths exercising fallback. Compile i686 or record the supported-target decision and classify any removed contract. |
| **0.10.5** | Core, intrinsics, types, facade. Close [minimal-feature lint](#HERMES-CLIPPY-NO-DEFAULT-FEATURES) and prove the feature graph from outside the workspace. | A clean registry fixture with facade defaults disabled still activates core `std` and `mnemosyne-memory` through intrinsics. Rerun `cargo tree -e features -i hermes-simd-core` on the candidate. Verify intended `std` and allocator combinations, including a genuinely minimal target build. Run the claimed Rust 1.95 MSRV separately from the 1.97.0 CI pin. |
| **0.10.6** | Core, facade, benches. Reconcile provider sources and run the [Themis affinity follow-up](#HERMES-NUMA-BINDING-ON-THEMIS-2026-09-29). | One Eunomia identity across provider and consumers. Check Mnemosyne allocation/deallocation, alignment and fallback under both allocator configurations. Check Themis bind/restore/refusal on the declared platforms. Check UTC rendering with the selected Horae provider. Record the standalone lock and normalized package graph. |
| **0.10.7** | Core, intrinsics, facade, benches. Close or prove superseded the [rescue queue](#HERMES-RESCUE-QUEUE) and [bench report oracles](#HERMES-BENCH-REPORT-TEST-ORACLES). | Account for every rescue hunk. At matching settings, compare sparse, complex and lane throughput plus warmed allocations against a fixed baseline. Record exercised ISA, input sizes, toolchain, repetitions and existing budgets. Verify report ordering with independent expected values. |
| **0.10.8** | All runtime libraries and examples. Rehearse Atlas integration with exact candidate artifacts. Bridge Leto-style unsigned CSR through the shared signed Hermes kernels. | Leto uses validated borrowed CSR for f32/f64 on native and fallback paths. Apollo checks representative transform results and dispatch. Coeus checks CPU operations and scalar identity. CFDrs, Kwavers and Metis each build and run an affected declared consumer path. Record each consumer revision, features, resolved source/version and value witness. |
| **0.10.9** | All members. Rehearse public compatibility and package installation. Close release-blocking findings and inventory remaining work. | Compare public APIs and features against published baselines, review direct and re-exported APIs, and verify all archives in dependency order from a standalone build. Check the release workflow's SemVer and package selection. Compile a clean external consumer and run the example, doctests and book checks. Run Atlas conformance and record disposition of unresolved release findings. |
| **0.10.10+** | Affected members. Continue one independently verifiable change or qualification slice per patch. | Every added row identifies a finding, owning crate, predecessor and exact-revision exit. Rerun affected consumer and package checks before opening beta. |

Run the macro track alongside the runtime track. **0.9.1** is the first
macro patch if expansion, diagnostics or packaging needs a compatible fix.
Use **0.9.2 onward** for discovered follow-ups, with **0.9.9+** available when
needed. The macro baseline remains **0.9.0** while only evidence changes.
Record its SemVer review and external expansion fixtures by the runtime
0.10.9 checkpoint. Verify that generated paths resolve with the documented
dependencies, including architecture markers used by `runtime_dispatch`. Move the
macro package and internal requirements into the joint v1 cohort at beta.

### v1.0.0 promotion

| Target | Exit evidence |
| --- | --- |
| **1.0.0-beta.1** | Freeze ADR 026 API, features, scalar identity, MSRV and target support across all five libraries. Package the cohort with exact prerelease dependency selection for rehearsal, including macros. Run the milestone, fresh consumer and Atlas handoff checks against those archives. Resolve or file remaining compatible fixes. |
| **1.0.0-beta.2+ / 1.0.0-rc.1** | Increment beta for compatible fixes that require a new candidate. At RC, repeat all required qualification checks on its exact source and artifacts. Record differential, property, performance, required CI and independent review evidence. Use native x86-64/AVX2 and AArch64/NEON for native claims, SDE for AVX-512 semantics, and ADR 026 for the scope of SVE and AMX claims. |
| **1.0.0-rc.2+ / 1.0.0** | Requalify each replacement RC. Before the stable merge, inspect the standalone lock, selected cohort, package dry runs and SemVer outcome. After the authorized release, match all five tags and registry checksums to source, run a fresh registry consumer at 1.0.0 and record the Atlas pin and consumer acceptance evidence. |

Keep [the changelog generator](#HERMES-CHANGELOG-GENERATOR) tied to the Atlas
decision and publish complete release notes through the available release
process. [Checklist folding](#HERMES-CHECKLIST-FOLD) can follow its existing
evidence migration plan after these sprint checks have a durable home.

## Milestone ladder

The [release scope](docs/adr/026-release-scope.md) defines the milestone.
The version ladder above schedules its qualification and the supporting crate work.

<a id="M-fused-scaled-spmv"></a>
## M-fused-scaled-spmv — Accumulate a scaled sparse product in one pass

- version: 1.0.0; needs: none.
- outcome: one runtime-dispatched `spmv_scaled_csr` call computes
  `y += alpha * A * x` for a validated CSR matrix and matches a scalar
  reference.
- exit: accumulate a scaled f32 CSR product: `cargo nextest run -p hermes-simd --no-tests=fail -E 'binary_id(=hermes-simd::sparse_tests) & test(=test_spmv_scaled_csr_matches_scalar_reference_f32)'`.
- exit: accumulate a scaled f64 CSR product: `cargo nextest run -p hermes-simd --no-tests=fail -E 'binary_id(=hermes-simd::sparse_tests) & test(=test_spmv_scaled_csr_matches_scalar_reference_f64)'`.
- exit: leave `y` unchanged at zero alpha: `cargo nextest run -p hermes-simd --no-tests=fail -E 'binary_id(=hermes-simd::sparse_tests) & test(=test_spmv_scaled_csr_zero_alpha_leaves_y_unchanged)'`.
- exit: run a scaled SpMV example that asserts its own result: `cargo run -p hermes-simd-examples --example scaled_spmv`.
- Source status: all three tests and the example are present on the reviewed default branch. Rerun all four on each release candidate.
- standing: no open `correctness` item; the conformance scan's installed-state
  assertions pass; the SemVer gate, the publish dry run, and the README,
  example and book builds pass.
- non-goals: native SVE, AMX or AVX-512 silicon evidence as a release gate,
  read prefetch, tensor model layers, demand-gated slice facades, crypto/hash.

<a id="HERMES-SPMV-ERROR-BOUND"></a>
## HERMES-SPMV-ERROR-BOUND — Document the scaled SpMV forward error [patch] — todo
- priority: verification; milestone: M-fused-scaled-spmv; needs: none; scope: `crates/hermes-simd-core/src/sparse/spmv.rs`, `crates/hermes-simd/tests/sparse_tests.rs`.
- basis: cd0dabd38e1fe02b793782794f8ecdd94a95b9eb; finding: non-gating F12 of the judge verdict on hermes#291.
- Outcome: the `SparseScaledSpMv` Rustdoc states a forward-error bound for
  inexact float inputs, derived from the reduction depth (lane blocks plus
  tail) and the scaling and `y` roundings; the integer-valued fixture checks none.
- Acceptance: `test_spmv_scaled_csr_forward_error_is_within_documented_bound`
  runs an inexact-input row set per float scalar against a wider reference
  and asserts the documented bound; the test does not exist today.
- Next step: locate and read the dot-product error analysis (Higham,
  Accuracy and Stability of Numerical Algorithms) before citing it, count the
  roundings in the kernel, derive the bound per backend reduction width, and
  place it beside `# Overflow`.

<a id="HERMES-SPMV-SCALED-DOCTESTS"></a>
## HERMES-SPMV-SCALED-DOCTESTS — Add doctests to the scaled SpMV entry points [patch] — todo
- priority: verification; milestone: M-fused-scaled-spmv; needs: HERMES-SPMV-DOC-RESIDUALS; scope: `crates/hermes-simd-core/src/sparse/spmv.rs`, `crates/hermes-simd/src/dispatch/ops.rs`.
- basis: cd0dabd38e1fe02b793782794f8ecdd94a95b9eb; finding: non-gating F11 of the judge verdict on hermes#291.
- Outcome: `SparseScaledSpMv::spmv_scaled` and the free
  `hermes_simd::spmv_scaled_csr` each carry a runnable doctest that asserts a
  computed `y`; neither has a code example today (`SimdOps::spmv_scaled_csr` does).
- Acceptance: `cargo test --doc -p hermes-simd-core -p hermes-simd -- spmv_scaled`
  passes and its output names a doctest for each of the two items.
- Next step: once HERMES-SPMV-DOC-RESIDUALS gives the `SimdOps::spmv_scaled_csr`
  doctest an `invariant:` `.expect` message (it reads "a valid CSR matrix" today),
  model both examples on it, each with a hand-computed expected `y`.

<a id="HERMES-SPMV-DOC-RESIDUALS"></a>
## HERMES-SPMV-DOC-RESIDUALS — Correct three scaled SpMV doc residuals [patch] — todo
- priority: verification; milestone: M-fused-scaled-spmv; needs: none; scope: `crates/hermes-simd/tests/sparse_tests.rs`, `crates/hermes-simd/src/dispatch/simd_ops.rs`, `docs/adr/026-release-scope.md`.
- basis: cd0dabd38e1fe02b793782794f8ecdd94a95b9eb; finding: non-gating F8(2), F13 and P2 of the judge verdicts on hermes#291 and hermes#292.
- Outcome: (1) the `FIXTURE_ROW_LENGTHS` comment (`sparse_tests.rs:56-58`)
  states that the lane decomposition of 17, 85 and 259 holds at 16 lanes
  only and that every loop is reached for power-of-two lane counts 2..64; (2)
  the `SimdOps::spmv_scaled_csr` doctest uses an `invariant:` `.expect`
  message; (3) the ADR 026 revision note cites hermes#291 and hermes#292.
- Acceptance: `git grep -n -E 'every lane count|a valid CSR matrix' -- crates/hermes-simd/tests/sparse_tests.rs crates/hermes-simd/src/dispatch/simd_ops.rs`
  returns no hit (two today), and the ADR 026 revision note names both PRs.
- Next step: edit the three sites.

<a id="HERMES-SPLIT-OVERSIZE-SPARSE-FILES"></a>
## HERMES-SPLIT-OVERSIZE-SPARSE-FILES — Bring `dispatch/ops.rs` and `sparse_tests.rs` under 500 lines [patch] — todo
- priority: tightening; milestone: M-fused-scaled-spmv; needs: HERMES-SPMV-ERROR-BOUND, HERMES-SPMV-SCALED-DOCTESTS, HERMES-SPMV-DOC-RESIDUALS; scope: `crates/hermes-simd/src/dispatch/ops.rs`, `crates/hermes-simd/tests/sparse_tests.rs`.
- basis: cd0dabd38e1fe02b793782794f8ecdd94a95b9eb; finding: non-gating F14 of the judge verdict on hermes#291.
- Outcome: `dispatch/ops.rs` (591 lines) and `sparse_tests.rs` (1757) each
  split into concern-named leaf modules of at most 500 lines; no behavior or
  public path changes.
- Acceptance: `wc -l` of every resulting file is at most 500 (591 and 1757
  today), and the leaf names (last `::` segment) of
  `cargo nextest list -p hermes-simd -E 'binary_id(=hermes-simd::sparse_tests)'`
  are the same set before and after, with every `test_spmv_scaled_csr_*` test
  left unqualified at the harness root so exact `test(=<name>)` filters hold.
- Next step: group `ops.rs` by operation family; make `sparse_tests` one
  harness (`tests/sparse_tests/main.rs`, binary id unchanged) with one module
  per kernel family, the scaled family at the root. It follows its needs.

<a id="HERMES-SPMV-OTHER-FORMAT-OVERFLOW"></a>
## HERMES-SPMV-OTHER-FORMAT-OVERFLOW — Document and test the integer overflow sites of the non-CSR SpMV formats [patch] — todo
- priority: verification; milestone: M-fused-scaled-spmv; needs: none; scope: `crates/hermes-simd-core/src/sparse/spmv.rs`, `crates/hermes-simd-core/src/sparse/spmv/sellp.rs`, `crates/hermes-simd-core/src/sparse/spmv/blocked_coo.rs`, `crates/hermes-simd-core/src/sparse/spmv/dense_with_mask.rs`, `crates/hermes-simd/tests/sparse_tests.rs`.
- basis: ecb3e23eb63b989024c71c18e1cf85bd5eb0ace6; finding: F4 of the judge verdict on hermes#321.
- Outcome: the `SparseSpMv::spmv` of SELL-p, blocked COO and dense-with-mask storage states which primitive-integer sites panic under overflow checks and which wrap, and says only what single-site mutants of the kernel tell apart; hermes#321 does this for CSR with rows built to overflow one site each (the panic message names the operation, not the site).
- Acceptance: one value-asserting test per format runs an `Exact` control and an overflowing witness per site; for each site, mutating that site alone to wrap fails a named row, recorded as a mutant table in the PR; a site no row kills is documented as not told apart. The `# Overflow` of `SparseSpMv::spmv` names the formats it covers, and the `# Panics` of each format's entry point lists its sites.
- Next step: read each kernel's accumulation and reduction calls, derive the witness rows as the CSR test does, then write the docs from the run.

<a id="HERMES-F16-REDUCTION-ERROR-ORACLE"></a>
## HERMES-F16-REDUCTION-ERROR-ORACLE — Derive the reduced-precision `sum` and `dot` error oracle [patch] — todo
- priority: verification; milestone: M-fused-scaled-spmv; needs: none; scope: `crates/hermes-simd/tests/property_tests.rs`.
- basis: 8d6eecf6d561c6bb97dbc0bde605ecb09b2c1dfd; finding: veto point and non-gating F7 of the judge verdicts on hermes#350.
- Outcome: `prop_sum_f16`, `prop_dot_f16` and `prop_mul_f16` stop comparing through `approx_eq_f16` (absolute `6.0e-1` or relative `2.0e-1`, underived), and the forward-error oracle covers each dispatched float whose standard-model bound is defined at its dispatched depth; the others get exact fixtures.
- Acceptance:
  - Greps, both empty: `git grep -n -E '(fn|mod) +([a-z0-9]+_)*b?f(4|8|16|32|64)(_[a-z0-9]+)*([^a-z0-9_]|$)|reduction_properties! *\( *([a-z0-9]+_)*b?f(4|8|16|32|64)([^a-z0-9]|$)' -- crates/hermes-simd/tests/property_tests.rs` (four lines today) and `git grep -n -E 'approx_|6\.0e-1|2\.0e-1' -- crates/hermes-simd/tests/property_tests.rs` (six lines today). The first matches any `fn` or `mod` name with an `f4`, `f8`, `f16`, `f32`, `f64`, `bf4`, `bf8` or `bf16` token in any position, so `prop_sum_bf16`, `prop_dot_within_forward_error_f16`, `approx_eq_bf16` and `prop_elementwise_mul_f16` match and `prop_sum_within_forward_error`, `wide_dot` and `x_f32` do not (probed with `git grep --no-index` on a sample file); another spelling of a format (`prop_sum_half`) is a reviewer reading, and so is a respelled helper (`close_enough` with `0.6` and `0.2`), which neither grep matches (probed) and the mutant clause below must catch; the second alternative reads the macro's first argument whatever its role, so a types-first invocation (`reduction_properties!(f32, f64, ...)`) matches too.
  - `cargo nextest run -p hermes-simd --no-tests=fail -E 'binary_id(=hermes-simd::property_tests)'` passes with a `sum` and a `dot` property for each of `F16`, `Bf16`, `F32` and `F64` that compares through the module doc's derived bound (depth and unit roundoff read from that format's accumulator: `Bf16`, `F32` and `F64` fold in their element type, `F16` is unread; `k u < 1`, as `gamma` asserts at `:43`), never through a per-format tolerance.
  - `F8`, `Bf8`, `F4` and `Bf4`: their emulated kernels fold every lane in the element type (`hermes-simd-intrinsics/src/lib.rs:113-145`) over 16 to 64 lanes (`scalar/emulated.rs:3-15`, `x86_64.rs:90-122`), so the fold alone is 15 rounding additions from `ZERO` (`lib.rs:140-145`) and the module's depth formula (`property_tests.rs:60-70`) gives `k >= 40` at 16 lanes, hence `k u >= 1` where `u` is the format's unit roundoff, `2^-4`, `2^-3`, `2^-2` and `2^-1` for E4M3, E5M2, E2M1 and E3M0 (locked eunomia 0.12.1, `src/types/floats.rs:29-50`); the fold alone is `15 u = 15/16 < 1` for E4M3 at n < 16, defined but vacuous; the PR records that derivation per format, and each format gets a bit-exact `sum` and `dot` fixture whose partial sums are representable in its value set, with no tolerance.
  - A mutant table in the PR: for each of `F16`, `Bf16`, `F32` and `F64`, a mutant of that format's backend horizontal sum that moves the result by more than the derived bound at the property's largest `n` and by at most twice it (scale taken from the bound, not `1 + 128 eps`, which is 2x for `Bf16`) must fail every `sum` and `dot` property of that format, a retained old one included, so the table fails if any retained property passes the mutant; a one-lane drop must fail each fixture. The `F16` multiply check compares each element with the one-rounding product within that format's unit roundoff (exact for a correctly rounded multiply), as `prop_elementwise_mul_equals_the_rounded_product` does for `f32` and `f64`.
- Rejects: renaming a property or helper while keeping its comparison (`prop_sum_bf16`, `approx_eq_half`), a scaled tolerance constant, deleting `prop_mul_f16`, and reusing the `f32` depth model unchanged for `F16`, whose accumulator width is unread.
- Evidence at basis: the three `_f16` properties compare through `approx_eq_f16` (helper `property_tests.rs:250-265`; calls `:273`, `:288`, `:308`); `RealField` is implemented for `f32`, `f64`, `F32` and `F64` only (locked eunomia 0.12.1, `Cargo.lock:302-305`; `src/impls/field.rs:12`, `:39`, `:75`, `:104`), so an oracle bounded on it excludes `F16` and `Bf16`. `SimdOps` is a blanket over the `Sealed` types (`dispatch/simd_ops.rs:11-24`, `dispatch/simd_ops/blanket_impls.rs:297-328`) bounded on `SimdKernel`, itself a blanket over `BackendKernel` (`hermes-simd-core/src/kernel/mod.rs:34`), and, on x86, on `Avx2FrameScalar`. `Bf16`, `F32`, `F64`, `F8`, `Bf8`, `F4` and `Bf4` get `BackendKernel` from `impl_emulated_kernel!` (`scalar/emulated.rs:3-15`, `x86_64.rs:90-122`, `aarch64/mod.rs:18-30`), which folds in the element type (`lib.rs:113-145`). `F16` has its own backend impls (`scalar/f16.rs:11`, `x86_64/avx2_f16.rs:178`, F16C frame `avx2_f16/frame.rs:76`, `x86_64/avx512_f16.rs:14`, `aarch64/neon_f16.rs:14`) and its accumulator width is unread. `Avx2FrameScalar` is implemented directly for `F16` (`avx2_f16/frame.rs:45`) and for the other formats by `impl_plain_avx2_frame!` (`:74`). All eight kernels exist on x86_64 and aarch64 (read, not compiled); i686 is unread.
- Next step: read the `F16` backends' accumulator (`scalar/f16.rs`, `x86_64/avx2_f16.rs`, `x86_64/avx512_f16.rs`, `aarch64/neon_f16.rs`), derive its depth and unit roundoff, and widen the oracle's bound to a trait that covers `F16` and `Bf16`.

<a id="HERMES-DOT-TOLERANCE-PIN"></a>
## HERMES-DOT-TOLERANCE-PIN — Pin the dot forward-error tolerance to its derived value [patch] — todo
- priority: verification; milestone: M-fused-scaled-spmv; needs: none; scope: `crates/hermes-simd/tests/property_tests.rs`.
- basis: 8d6eecf6d561c6bb97dbc0bde605ecb09b2c1dfd; finding: non-gating F1 of the judge verdicts on hermes#350.
- Outcome: a loosening of `forward_error_tolerance` fails a named test. `forward_error_tolerance_rejects_a_flipped_tail` (`property_tests.rs:228-237`) pins only from above: a flip of three unit terms moves the result by `6` against a tolerance of about `1.96e-2` at n = 1003 (f32), so a `100x` loosening, `(kernel + reference) * majorant * 100.0` at `:84`, passes all ten `property_tests` tests (relayed from the judge run at the PR head, whose `property_tests.rs` blob equals this basis's; not rerun).
- Acceptance: `cargo nextest run -p hermes-simd --no-tests=fail -E 'binary_id(=hermes-simd::property_tests) & test(=test_forward_error_tolerance_matches_its_derivation)'` passes. At n = 1003 and majorant 1003 it asserts `forward_error_tolerance::<f32>` is `1.960935804945484e-2` and `::<f64>` is `2.8440161337078623e-10`, each within a relative difference derived from the f64 roundings of `gamma` and the final sum; these are `(gamma_k(eps) + gamma_1003(2^-52)) * 1003` in exact rational arithmetic with eps = `2^-23` and k = 164 = 2 * 65 + 3 + 30 + 1 for f32, eps = `2^-52` and k = 274 = 2 * 128 + 3 + 14 + 1 for f64, from the depth derivation at `:47-59`. The test fails for the `100x` mutant, for a `0.5x` mutant and for dropping the `+ 1` tail term of `kernel_rounding_depth`.
- Rejects: an inequality-only pin such as `tolerance < 1.0`, which a `0.5x` mutant satisfies, and an expected value copied from the function's own output.
- Next step: add the test beside the flipped-tail fixture, re-derive both constants from the module doc before use, and record the three mutant results in the PR.

<a id="HERMES-DOT-ORACLE-DOC-NAMES"></a>
## HERMES-DOT-ORACLE-DOC-NAMES — Correct the dot oracle's validity figure and fixture and module names [patch] — todo
- priority: verification; milestone: M-fused-scaled-spmv; needs: none; scope: `crates/hermes-simd/tests/property_tests.rs`.
- basis: 8d6eecf6d561c6bb97dbc0bde605ecb09b2c1dfd; finding: non-gating F2, F6 and F7 of the judge verdicts on hermes#350.
- Outcome: (1) the module doc (`:21-24`) gives `1e-41` as the per-draw chance of a subnormal `f32` operand; that holds for the `+-1000` sum draws only (`2^-126 / 1000`), and the `+-100` dot and multiply draws give `2^-126 / 100`, about `1.2e-40`. (2) `test_reduction_fixtures_satisfy_the_forward_error_oracle` (`:240`) bundles three checks under a name that fits fewer: the ones fixture asserts exact equality, stronger than the oracle, and the flipped-tail check asserts a rejection. (3) `reduction_properties!(binary32, f32)` and `(binary64, f64)` (`:165-166`) name modules for a format.
- Acceptance: `git grep -n -F '1.2e-40' -- crates/hermes-simd/tests/property_tests.rs` has one hit, in the module doc beside `1.2e-41` for the sum draws (none today). `git grep -n -E 'reduction_properties!\(binary' -- crates/hermes-simd/tests/property_tests.rs` is empty (two lines today). `cargo nextest list -p hermes-simd -E 'binary_id(=hermes-simd::property_tests)'` lists one test per fixture check, each named for what it asserts, and no `test_reduction_fixtures_satisfy_the_forward_error_oracle`, while each of the three property leaf names (last `::` segment) is still listed at least twice (a count: the scope names carry no format, so which entry is which format is a reviewer reading).
- Rejects: dropping an instantiation or a fixture check, and folding the fixtures into a property to remove the name. The grep catches only the `binary` spelling; whether a replacement scope name meets the naming prohibition is the reviewer's reading.
- Next step: edit the doc, split the fixtures test, and name the instantiation scopes under the generic-instantiation rule (one invocation over the shipped list, names that state the property).

<a id="HERMES-CHANGELOG-GENERATOR"></a>
## HERMES-CHANGELOG-GENERATOR — Generate the changelog from conventional commits [patch] — blocked
- priority: verification; milestone: M-fused-scaled-spmv; needs: none; scope: `CHANGELOG.md`, `.github/workflows`.
- basis: cd0dabd38e1fe02b793782794f8ecdd94a95b9eb; finding: non-gating F9 of the judge verdict on hermes#291.
- Outcome: released `CHANGELOG.md` sections are generated from conventional-commit
  subjects at release time, not hand-edited as its "Unreleased" sections are today.
- Acceptance: a committed check regenerates the changelog through the latest
  release tag and exits 0 against the committed released sections, non-zero when
  one is hand-edited; no hand-maintained Unreleased section remains (four today).
- Blocker: the generator is a stack decision, not a hermes choice; [ADR 0068](../../docs/adr/0068-publish-on-version-change.md)
  keeps release-plz as the candidate if the stack adopts generated changelogs
  and none is adopted. Re-open trigger: the stack adopts a generator.
- Next step: the decision also places the version pin (no tool manifest exists;
  `ci.yml` has one unversioned `tool:` input); then add the generator's configuration
  path to scope, convert the sections and add the check.

<a id="HERMES-RESCUE-QUEUE"></a>
## HERMES-RESCUE-QUEUE — Port the rescue PR work or prove it superseded [0.10.7] — todo
- priority: correctness; milestone: M-fused-scaled-spmv; needs: none; scope: `crates/hermes-simd-core`, `crates/hermes-simd-intrinsics`, `crates/hermes-simd`, `crates/hermes-simd-benches`, `gap_audit.md`.
- basis: 6cd3cade7549643eeeb1d9d08bdf105231d6b542; finding: non-gating N5 of the judge verdict on hermes#294, F1, F3 and F5 of the judge verdict on hermes#295; F2, F3 and F5 of the judge verdict on hermes#303.
- Outcome: every hunk of `refs/pull/221/head`, taken as `git diff 513c3ea742c09a6a213231a63376c6da9c33ffc0 <head>`, is ported onto current main (verified, merged) or superseded: its fix-forward port onto main is empty, shown by the main commit and the `path:line` at it that holds each changed line's effect, plus `git show --remerge-diff` for a merge port. Any other drop needs explicit user instruction.
- Acceptance: the delivering PRs account for every hunk of the pull head: a ported hunk appears in a delivering PR's diff against main with a test or build proving it applies; a superseded hunk gives the evidence above; a user-instructed drop cites the instruction. A hunk with none of these fails; the `merge-tree` exit code is not an acceptance check, because a merge port always passes it and an adapted port can conflict.
- Evidence at basis: the head is not merged and the work survives only in the pull ref. Landed-work proof fails (`git merge-tree --write-tree origin/main <head>` exits 1 with conflicts at 6cd3cade).
  - `refs/pull/221/head` (`rescue/hermes-audit-20260928`): 1 commit, 22 files (+1857/-1831). At 6cd3cade five of them equal main's blob (`git rev-parse <rev>:<path>` of both): `hermes-simd-benches/src/main.rs`, `hermes-simd-core/src/sparse/cow.rs`, `hermes-simd-core/src/tiling.rs`, `hermes-simd-intrinsics/src/x86_64/amx.rs` and `hermes-simd/src/tile_matmul.rs`; the other 17 differ, four of them because they are the new split files, which main lacks. The head flattens 9 `mod.rs` modules to `<name>.rs`; none of the 8 that hermes#299 (merge c26922c) flattened has a `mod.rs` at 6cd3cade, and `dense_tests.rs` is not split on main. The ninth was flattened earlier: `scalar/mod.rs` became `scalar.rs` in 38e741037b987f57645a28129747c0f7481fc174, and its bodies moved to `scalar/float_kernel.rs` and `scalar/emulated.rs`, so that hunk conflicts on main's layout.
  - Accounted by hermes#299: eight of the nine R100 renames (`sparse`, `sparse/cow`, `tensor/view`, `tiling`, `bitboard/kogge_stone`, `x86_64`, `x86_64/amx`, `tile_matmul`), with identical `cargo nextest list` names before and after. Superseded: `scalar/mod.rs`, whose effect `crates/hermes-simd-intrinsics/src/scalar.rs` is the module root at main since 38e741037b987f57645a28129747c0f7481fc174 (R100 `scalar/mod.rs` -> `scalar.rs`).
  - Accounted by hermes#300: `hermes-simd-benches/src/{main,report}.rs` (ported: `ParamValue` is a total order by variant rank then `f64::total_cmp`, with `PartialEq`, `PartialOrd` and `Ord` written from one `cmp`, the crate-level `derive_ord_xor_partial_ord` allow is gone, tests `param_value_*` and `render_group_sorts_rows_with_a_nan_parameter_last`), `x86_64/avx512_tiling.rs` hunk 2 (ported: one `avx512_unpack_dispatch!` for the four unpackers, whose no-std probe now checks every feature of the std probe), `gap_audit.md` (ported: `58c31a9`/`df32296` are unreachable from main, `7943dc6`/`a2ca807` are their landed commits). Superseded: `avx512_tiling.rs` hunk 1, whose effect is the deleted duplicate `SAFETY:` line at 44874cb, `avx512_tiling.rs:271-273`; only comment wrapping differs.
  - Accounted by hermes#302: `dispatch/axpy.rs` with `axpy/tests.rs` (ported onto main's text: the `tests` module body of main 89ec519, including `axpy_pair` which the rescue base lacks, moved dedented into `#[cfg(test)] mod tests;` with two statements reflowed by rustfmt (four lines to three, at `crates/hermes-simd/src/dispatch/axpy/tests.rs:358` and `:388-389` of 6cd3cade), besides the cast-converted statements, which rustfmt also re-wrapped, and every `as` cast replaced by `eunomia::F32::from_count` or `F64::from_count`, the eunomia count conversion, so the cast gate sees no bare `as` on a moved line; module path `dispatch::axpy::tests` and every test name unchanged).
  - Accounted by hermes#312: `tests/vector_slice_tests.rs` with `vector_slice_tests/slice_memory_ops.rs` (ported: main's lines 6-370 of 6cd3cade move unchanged into the child module `slice_memory_ops`, declared by `#[path]` as `consumer_vectorize.rs` does; the `as usize` address casts at `:68`, `:82` are `.as_ptr().addr()`, the two `(i + 1) as f32` casts are `F32::from_count(i + 1).0` (`eunomia::F32`); test names gain the `slice_memory_ops::` prefix, otherwise identical by `cargo nextest list`; `j as i8` at `vector_slice_tests.rs:526` stays in the parent, unmoved).
  - Accounted by hermes#313: `tests/tiling_tests.rs` with `tiling_tests/tiling_ops.rs` (ported onto main's text, which dropped the `items_after_statements` expect and hoisted the test-local `Bf16`/`F32` import since the rescue base: main's lines 152-508 of d2768ca move into the child module `tiling_ops`, declared by `#[path]`; the child hoists `use eunomia::{Bf16, F32};` to its top; the fifteen count-valued `as f32` casts are `F32::from_count(..).0`, the two byte reinterpretations are `u8::try_from(..)` with an `invariant:` expect then `.cast_signed()`, and `i as i32` is `i32::try_from(i)` with an `invariant:` expect; test names gain the `tiling_ops::` prefix, otherwise identical by `cargo nextest list`).
  - Accounted by hermes#316: `tests/dense_tests.rs` with `dense_tests/dense_arithmetic.rs` (ported unchanged apart from casts: main's lines 9-386 of 34f00ce, identical to the rescue child, move into the child module `dense_arithmetic`, declared by `#[path]`; the child imports `eunomia::{F32, F64}`; the eight count-valued casts (`:37`, `:40`, `:150`, `:151`, `:171`-`:174` of 34f00ce) are `F32::from_count(..).0` and `F64::from_count(..).0`; test names gain the `dense_arithmetic::` prefix, otherwise identical by `cargo nextest list`).
  - The final split from [hermes#221](https://github.com/ryancinsight/hermes/pull/221) moves the current three dispatch tests to `tests/dense_tests/dense_dispatch.rs`. Their bodies are preserved. Before and after discovery has the same 26 test leaf names and the same `hermes-simd::dense_tests` binary ID. The moved tests gain the `dense_dispatch::` prefix.
- Next step: close the rescue item after the [0.10.7 hosted checks](checklist.md#0107-benchmark-report-and-dense-test-split) pass.

<a id="HERMES-NUMA-BINDING-ON-THEMIS-2026-09-29"></a>
## HERMES-NUMA-BINDING-ON-THEMIS-2026-09-29 — Delegate affinity to Themis 0.11.6 [minor] — todo

- priority: tightening; milestone: M-fused-scaled-spmv; needs: none; scope: `crates/hermes-simd-core/src/numa`.
- Outcome: exact processor binding and the Windows NUMA guard use the published Themis affinity API. Preserve Linux nested confinement, Windows effective group coverage, typed refusal, and allocation-free restoration.
- Acceptance: the hosted Linux and Windows tests assert the applied and restored processor sets by value. Core compiles without default features on both targets. Hermes owns no platform processor-affinity FFI.
- The optional Linux libnuma node mask and page residency remain separate.
- Provider: `themis-topology` 0.11.6, published from [Themis #163](https://github.com/ryancinsight/themis/pull/163).
- Evidence and hosted checks are in the [affinity migration checklist](checklist.md#shared-themis-affinity).

<a id="hermes-numa-reallocation"></a>
## HERMES-NUMA-REALLOCATION — Reuse same-alignment NUMA allocations [0.10.6] — todo

- priority: tightening; milestone: M-fused-scaled-spmv; needs: none; scope: `hermes-simd-core` allocator and facade tests.
- Outcome: both allocator configurations attempt native reallocation for equal alignments. The shared copy path handles an alignment change and preserves the original allocation on failure. Successful moves and shrinks invalidate cached residency.
- Evidence and hosted qualification are in the [0.10.6 checklist](checklist.md#0106-provider-and-allocator-qualification).

<a id="HERMES-AVX512-UNPACK-X86-32"></a>
## HERMES-AVX512-UNPACK-X86-32 — Limit x86 unpack dispatch to x86-64 [0.10.4] — todo
- priority: verification; milestone: M-fused-scaled-spmv; needs: none; scope: `crates/hermes-simd-intrinsics/src/x86_64.rs`, `crates/hermes-simd-intrinsics/src/x86_64/avx512_tiling.rs`.
- basis: 4cd0bdbf245b4264fe823e71ae53920c9c9cfe37; finding: non-gating F1 of the judge verdict on hermes#300.
- Outcome: `hermes-simd-intrinsics` compiles on every target its `cfg` gates admit, or its gates admit only `x86_64`.
- Acceptance: `cargo check -p hermes-simd-intrinsics --target i686-pc-windows-msvc` exits 0, or the `any(target_arch = "x86", target_arch = "x86_64")` gates at `x86_64.rs:3`, `:8` (the `_mm_sfence` call) and `:85` narrow to `x86_64` and the README states 32-bit x86 is unsupported.
- Evidence at basis: the `avx512_unpack_dispatch!` macro names `eunomia::unsafe_intrinsics::avx512::*` in an `unsafe` call outside any arch gate (`avx512_tiling.rs:390-391`); eunomia exports `unsafe_intrinsics` only under `any(target_arch = "x86_64", target_arch = "aarch64")` (`eunomia` `lib.rs:51-52`); `x86_64.rs:8` calls `core::arch::x86_64::_mm_sfence` under the x86 gate. Base already failed there, so it is not a regression of hermes#300. The i686 build itself was not run.
- Implementation: narrowed the intrinsics gates to x86-64 and recorded that target scope in the README. x86-64 Linux intrinsics and Windows facade test targets compiled locally. [PR #334](https://github.com/ryancinsight/hermes/pull/334)

<a id="HERMES-AVX512-UNPACK-PROBE-COVERAGE"></a>
## HERMES-AVX512-UNPACK-PROBE-COVERAGE — Consolidate packed unpack dispatch and cover the Bf4 wrapper [0.10.4] — todo
- priority: verification; milestone: M-fused-scaled-spmv; needs: none; scope: `crates/hermes-simd-intrinsics/src/x86_64/avx512_tiling.rs`, `crates/hermes-simd/tests/types_tests.rs`.
- basis: 4cd0bdbf245b4264fe823e71ae53920c9c9cfe37; finding: non-gating F2 and F7 of the judge verdict on hermes#300.
- Outcome: the runtime probe names the features its callee's `#[target_feature]` requires, and every `avx512_tiling::unpack_*` entry point has a caller or test.
- Acceptance: the `bf8`, `bf4` and packed-`bf4` probes check `avx512f`, `avx512bw` and `avx512vl` (callee `target_feature` is `avx512f,avx512bw,avx512vl`), or a comment proves bw implies f at runtime; `avx512_tiling::unpack_bf4_to_bf16` is exercised by a value test alongside the existing calls at `types_tests.rs:1413`, `:1454`, `:1590`, or deleted with its re-export check.
- Evidence at basis: probes read `avx512bw` and `avx512vl` only (`avx512_tiling.rs:405`, `:421`, `:437`); the implication holds statically (judge: `rustc --print cfg -C target-feature=+avx512bw` lists `avx512f`). `git grep -n 'avx512_tiling::unpack_bf4_to_bf16'` finds no caller; `types_tests.rs:1105` calls `eunomia::unpack_bf4_to_bf16`, not the wrapper.
- Implementation: share BF4, BF8 and F4 dispatch across typed Eunomia conversions. Share signed INT4 scalar tails and widen the NEON loop to 16 input bytes. Hosted x86-64 runtime coverage remains open. [Sprint checklist](checklist.md#0104-packed-unpack-dispatch) · [PR #334](https://github.com/ryancinsight/hermes/pull/334)

<a id="HERMES-CLIPPY-NO-DEFAULT-FEATURES"></a>
## HERMES-CLIPPY-NO-DEFAULT-FEATURES — Isolate the minimal runtime feature graph [0.10.5] — todo
- priority: verification; milestone: M-fused-scaled-spmv; needs: none; scope: core, intrinsics, types and facade feature forwarding, scalar fallbacks, and intrinsics test imports.
- basis: 4cd0bdbf245b4264fe823e71ae53920c9c9cfe37; finding: non-gating F6 of the judge verdict on hermes#300, and its residual note.
- Outcome: an external facade consumer with defaults disabled resolves neither the core `std` feature nor Mnemosyne. F16/F32/F64 scalar kernels share Eunomia FMA and square-root implementations, and archive support builds with `alloc` and `bytecheck`.
- Acceptance: strict all-target intrinsics Clippy passes with defaults disabled. A bare-metal target builds the minimal facade. Native consumers can select either `std` or `mnemosyne-memory` independently, and both are active in the default build.
- Evidence and remaining checks are in the [0.10.5 sprint checklist](checklist.md#0105-minimal-runtime-features).

<a id="HERMES-BENCH-REPORT-TEST-ORACLES"></a>
## HERMES-BENCH-REPORT-TEST-ORACLES — Qualify borrowed benchmark reporting and independent ordering oracles [0.10.7] — todo
- priority: verification; milestone: M-fused-scaled-spmv; needs: none; scope: `crates/hermes-simd-benches/src/report.rs`.
- basis: 4cd0bdbf245b4264fe823e71ae53920c9c9cfe37; finding: non-gating N2 and N5 of the second judge verdict on hermes#300.
- Outcome: no `ParamValue` ordering test restates the implementation's expression or depends on an arbitrary NaN sign.
- Acceptance: the variant oracle compares fixture positions for Numeric < String < None. The rendered table oracle supplies both signs of NaN with explicit bit patterns and checks numeric order, function tie-breaking and stable duplicate order.
- Evidence at basis: the NaN test expects `["1","2","3","4","NaN"]` (`report.rs:466-477`); `"NaN"` parses to `f64::NAN`, whose sign is "arbitrary" (rust-src 1.97.0 `core/src/num/f64.rs:501-504`), and `ParamValue` orders a sign-set NaN first (`report.rs:11-12`). The tuple `(0, 1, 2)` at `:394-400` already pins the ranks, so N2 is redundancy, not a missing check. No failing platform is known.
- Implementation: share borrowed report rows and regression keys, parse report parameters once, and append formatted fields directly to the report buffer. Compare Markdown, the baseline JSON and regression output with the fixed input fixture.

<a id="HERMES-CHECKLIST-FOLD"></a>
## HERMES-CHECKLIST-FOLD — Fold `checklist.md` into the board and delete it [patch] — todo
- priority: verification; milestone: M-fused-scaled-spmv; needs: none; scope: `checklist.md`, `backlog.md`, `gap_audit.md`, `README.md`.
- basis: a67f028425adf4cd6b0d98e373fe75ab6aafbaa5; finding: F4 of the judge verdict on hermes#303.
- Outcome: no checklist file remains; each fact `checklist.md` holds lives in its one home, a board item, a `gap_audit.md` risk or the commit history.
- Acceptance: `git ls-files checklist.md` is empty; `board_checklist_files` of `board_schema_counts` in `python scripts/atlas-conformance.py` reads 0 for hermes (1 at basis); `git grep -n 'checklist\.md' -- . ':!CHANGELOG.md' ':!.githooks'` is empty. Each of the 36 open `- [ ]` boxes at basis outside the 12 lines before `## HERMES-MACOS-NATIVE-20261013` is accounted: it becomes or joins a board item or a `gap_audit.md` risk, cited by ID; or it is closed with the evidence that settles it; or it is deleted as superseded with the commit that supersedes it. Closed boxes and delivery narrative delete, because commits and PRs hold them.
- Evidence at basis: outside the 12 lines (2 open boxes) before `## HERMES-MACOS-NATIVE-20261013`, 744 lines (numbered as without those 12), 53 `##` headings, 36 open boxes: 17 from `## Stable release checklist` through `## HS-ARGEXTREMA-ONE-PASS-2026-08-27` (lines 3-247, 245 lines), 1 from `## HS-EXACT-LANE-DISPATCH-2026-08-27` through `## ATLAS-ORPHAN-MODULES-096-HERMES` (lines 248-457, 210 lines), 18 from `## HS-429` through `## HS-401` (lines 458-744, 287 lines). Lines 1-2 are the file title and a blank line. `README.md:401` links the file. `.githooks/pre-push:1577` only exempts `checklist.md` from its ownership walk; the hook is stack-owned and not edited here.
- Slices: three PRs, one per heading range above, each deleting its range and adding at most 90 board or risk lines, so each stays under 400 changed lines; the last also deletes the file, title lines included, and edits `README.md:401`.
- Next step: classify the 17 open boxes of the first range against the board and `gap_audit.md`, file the survivors, delete the range.

## Legacy HS-4xx record — open items and measured limits

In full: the open measurement items, the limits they rest on, and the rejected refactors. The rest of the era is one line each below.

- [x] [minor] **HS-437 — lane scratch buffers are sized to the workspace
  maximum.** The `SimdKernel` default methods and `kernel_helpers` declare
  scratch as `[MaybeUninit<T>; MAX_SIMD_LANES]` with `MAX_SIMD_LANES = 64`,
  the widest backend/type pair in the workspace, rather than the backend's own
  `LANE_COUNT`. `interleave`/`deinterleave` each declare four such buffers, so
  a NEON `f64` call (2 live lanes) reserves 2 KB of stack to move 32 bytes.
  Correctness is not affected — the buffers are deliberately over-sized, not
  over-read, and `LANE_BOUND_CHECK` pins the bound at compile time.
  `Self::LANE_COUNT` cannot be an array length in a default body on stable, so
  the fix is an associated `type LaneBuffer` (or const-generic lane parameter)
  that each backend fixes to its exact width.
  Closure evidence: release assembly wrappers for the default `interleave`
  path at Scalar f64, emulated `SveArch` f64, and AArch64 NEON f64 show no
  stack allocation in the wrapper. x86-64 emits register moves/instructions
  directly; AArch64 emits `zip1`/`zip2` and `stp` directly. The AArch64 target
  emitted assembly before its Windows-host linker rejected the foreign
  `--eh-frame-hdr` option; no cross-target execution claim is made. The typed
  `LaneBuffer` refactor is therefore not justified: LLVM already removes the
  over-sized source arrays from these default-path frames, while
  `MAX_SIMD_LANES` remains the compile-time safety bound.

  Re-measured 2026-08-15, independently, because one of the three data points
  above does not support the conclusion it was cited for: **NEON overrides
  `interleave`/`deinterleave`** (`aarch64/neon_f32.rs`, `neon_f64.rs`), so the
  NEON f64 wrapper measures a native override, not the default body. AVX2 —
  the backend that actually takes the default path on x86-64 — was not covered.
  The conclusion holds, but on different evidence:

  | probe (release, `--emit asm`) | lanes | `sub rsp` | rsp/rbp traffic |
  |---|---:|---:|---:|
  | Scalar f32 / f64 | 4 / 2 | 0 | 0 |
  | SveArch f32 / f64 | 16 / 8 | 0 | 0 |
  | AVX2 f32 / f64 | 8 / 4 | 0 | 0 |
  | AVX2 f64, `interleave` alone | 4 | 0 | 0 |

  Each probe is an `#[inline(never)] extern "C"` wrapper so it owns its
  prologue; the AVX2 ones carry `#[target_feature(enable = "avx2,fma")]`. The
  full-chain probes run `interleave` + `deinterleave` + `reverse` +
  `swap_adjacent` — ten `[MaybeUninit<T>; 64]` declarations, up to 5 KB at f64
  if any of it materialised. None does.
  The instrument was checked rather than trusted, since a zero reading and a
  measurement of nothing look identical: `hs437_avx2_f64_interleave_only`
  emits `vaddsd` / `vunpcklpd` / `vaddpd` / `vshufpd` / `vaddsd` / `retq` —
  the four 512-byte arrays lowered to one `vunpcklpd`. `SveArch` f64, whose
  vector is an emulated array and so the hardest case for SROA, emits twelve
  register instructions and zero `(%rsp)`/`(%rbp)` operands.
  Per repository convention (see the note in `benches/permute.rs`) the probe
  was a one-off and is not committed; it is reconstructible from this record.
  Conclusion unchanged and now covering the default path on this host: the
  typed `LaneBuffer` refactor buys nothing measurable. Re-open only if a future
  backend's default-path frame shows a non-zero `sub rsp`.

- [x] [patch] **HS-428 — identify and assert per-runner backend coverage.**
  Backend selection is automated from runtime probes, which is correct, but a
  probe-guarded test that does not run does not fail either — it skips, and a
  skip is indistinguishable from a pass. That is how this workspace carried a
  green CI in which no AVX-512 path had ever executed.
  Primary mechanism (real hardware, no emulation): `TargetId::{ALL, from_name,
  supported_on_host, is_architecture_applicable}` let a harness enumerate the
  closed set and identify what the host executes. A coverage test prints the
  matrix in every job via a `--no-capture` step and asserts against
  `HERMES_EXPECTED_TARGETS`, declared per runner as configuration: the aarch64
  runner must execute NEON on real silicon, the x86 runner must execute AVX2.
  The report distinguishes three outcomes — executes, NOT COVERED (architecture
  applies, CPU lacks it), n/a (different architecture) — because collapsing the
  last two makes an ARM log read as missing AVX-512.
  Fallback only where no selectable silicon exists: AVX-512 cannot be requested
  on GitHub-hosted runners (some x86 machines have it, some do not, and this
  repository had no self-hosted runners), and AMX is unavailable there
  entirely. `test-avx512-sde` therefore ran the suite under Intel SDE emulating
  Sapphire Rapids (444/444 in 176s, ~11x native) through the cargo target
  runner, so only test binaries paid the cost. Its identification step ran under
  the emulator too, so passing was a hard assertion that SDE satisfies the
  runtime probes rather than merely not breaking. It used a dedicated
  `[profile.sde]` 300s budget; the 30s native budget was untouched. The job and
  profile remain the deterministic semantic gate; HS-429 adds best-effort
  native timing on hosted silicon.
  Known limit: SDE validates semantics, never performance — any benchmark claim
  still requires real silicon. See HS-429.

- [ ] [minor] milestone: M-fused-scaled-spmv; **HS-429 — real AVX-512/AMX silicon for performance evidence.**
  SDE gives deterministic semantic coverage but cannot support a performance
  claim, so HS-427's "override beats the default" acceptance is unsatisfiable
  under emulation. Acceptance: an AVX-512 job on real silicon whose coverage
  step asserts `scalar,avx2,avx512` without the emulator, plus a criterion
  baseline captured there. If a deterministic real-silicon source were adopted,
  the SDE job would become redundant and be deleted rather than kept alongside.
  Decided 2026-08-16: the RunsOn Flex `family=c7i` option (AWS account,
  CloudFormation stack, license key, GitHub App install — user-side
  provisioning) was rejected; billing the user's own cloud account to pin an
  instance family was the wrong cost. Instead `test-avx512-hosted` runs on the
  existing GitHub-hosted x86 pool and covers AVX-512 on a best-effort basis:
  it records the machine class, asserts `scalar,avx2` plus `avx512` only when
  the host silicon has it, and captures the permute A/B (`--save-baseline
  avx512-native` then generic-default compare) only on such hosts. Hosts
  lacking the silicon print AVX-512 as NOT COVERED in the coverage report and
  skip the benchmark loudly, so coverage never degrades silently; the SDE job
  is retained as the deterministic semantic gate, since hosted x86 is
  heterogeneous — that determinism was the premise that made SDE redundant,
  and it no longer holds. Drafted as `test-avx512-hosted` alongside the
  retained `test-avx512-sde` job; `[profile.sde]` stays. AMX admission remains
  kernel-dependent and is never asserted.

- [x] [minor] **HS-427 — native permute overrides beyond AVX2 reverse.**
  Delivered with one premise falsified. AVX-512 f32/f64 override all three ops
  (`vpermps`/`vpermpd` for reverse, `vpermi2ps`/`vpermi2pd` for the two-vector
  permutes, whose index space is the flat `a || b` concatenation the trait
  contract is written on); NEON f32/f64 override all three (`rev64` + `ext`,
  `zip1`/`zip2`, `uzp1`/`uzp2` — NEON's zip/uzp are whole-register, so at
  128-bit width they *are* the flat operations). Correctness is verified by the
  existing HS-424 differential and round-trip tests on the SDE and aarch64
  runners, unchanged.
  **The AVX2 interleave/deinterleave overrides were written, measured, and
  removed.** `unpack` + `permute2f128` is a *37% regression* against the
  generic store/permute/load default at L1-resident size (two runs agree,
  p < 0.05), and deinterleave was neutral-to-negative. LLVM already lowers the
  generic default's stack round-trip into good shuffle sequences, so the
  hand-written cross-half fixup buys nothing and costs latency. AVX2 `reverse`
  survives on measurement: 10.4% faster at 1024 f32, 2.8% at 1024 f64.
  Committed `benches/permute.rs` is the regression baseline. Measure at the
  L1-resident size — at 16384 elements the working set spills and the permute
  cost disappears into memory traffic, which is why the two sizes disagree.
  Residual: AVX-512 and NEON override *performance* is unverified. SDE cannot
  measure it (HS-429) and the aarch64 job runs no benchmark. Given the AVX2
  result, these may not pay either; they are kept as correctness-equivalent
  canonical lowerings, not as a speed claim. Follow-up HS-430.

- [ ] [patch] milestone: M-fused-scaled-spmv; **HS-430 — measure the AVX-512 and NEON permute overrides.**
  HS-427 shipped them on correctness alone. The AVX2 result — a hand-written
  native sequence losing 37% to the generic default — is the reason this cannot
  be assumed. Method: the override-versus-default comparison HS-427 used, which
  is a `#[cfg(any())]` gate on the override plus a criterion
  `--save-baseline`/`--baseline` pair on a quiet host. NEON needs a bench step
  on the existing aarch64 runner; AVX-512 needs HS-429's real silicon.
  The aarch64 workflow now runs the existing `permute` Criterion target twice:
  first with the native NEON methods and a `neon-native` saved baseline, then
  with the three NEON overrides disabled by the explicit
  `hermes_benchmark_generic_default` benchmark configuration and compared
  against that baseline. The command is bounded at 300 seconds and uses the
  same inputs, groups, and Criterion settings in both runs, so the result is a
  real-silicon A/B measurement rather than a compile-only claim.
  Acceptance: each override either shows a significant win and stays, or is
  deleted like the AVX2 pair.
  UNBLOCKED as of HS-428 — both preconditions were already satisfiable and the
  original entry was wrong to defer on runner availability. aarch64 has had a
  native `ubuntu-24.04-arm` job running the full suite all along (and
  `cargo check --target aarch64-unknown-linux-gnu` type-checks NEON locally
  with no ARM hardware); AVX-512 is now executed under SDE. The HS-424
  differential and round-trip tests already contain the per-backend branches,
  so an override is validated on push.
  HS-424 left `interleave`/`deinterleave` on the generic default for every
  backend, and `reverse` native only on AVX2. AVX-512 can express all three in
  one instruction (`_mm512_permutexvar_ps` for reverse, `_mm512_permutex2var_ps`
  for the two-vector permutes); NEON needs `vrev` plus a half swap for reverse
  and `vzip`/`vuzp` for the pair ops, which do match flat semantics at 128-bit
  width. AVX2 flat interleave needs `unpack` plus `permute2f128` because
  `unpack` is per-128-bit-half. Not shipped in HS-424 because the index math is
  unverifiable on the developer host, which reports avx512f=false and is not
  aarch64, and untested permute index math silently returns plausible-but-wrong
  lanes. That reasoning was right about the risk and wrong about the remedy:
  the verification exists in CI, so the overrides are written and pushed rather
  than deferred. Acceptance: the existing HS-424 differential and round-trip
  tests pass unchanged against each native override on the aarch64 and SDE
  jobs, plus a benchmark showing the override beats the store/permute/load
  default.
  The hosted aarch64 comparison ran in PR #37's exact source-head workflow
  (run `31694336159`). `reverse_f32` and `reverse_f64` were statistically
  unchanged against the generic default, so both NEON overrides were deleted.
  Large `interleave_f32` and `deinterleave_f32` improved 1.27% and 1.40%
  respectively; their native overrides remain. The smaller rows were within
  Criterion's noise threshold. AVX-512 performance remains open under HS-429
  because SDE is semantic evidence only.

## Atlas in-house replacement roadmap — hermes slice [arch]

hermes is the Atlas **SIMD SSOT** (data-parallel lanes), replacing std::simd / packed_simd
and hand-rolled intrinsics. Scope boundary: hermes owns SIMD only; thread-level **MIMD**
is moirai's domain, GPU is the `hephaestus` substrate (wgpu + CUDA) via coeus/apollo. Work to make hermes the
complete SIMD substrate for leto-ops/coeus hot kernels:
- [ ] [minor] milestone: M-fused-scaled-spmv; Stage C1: dedicated AVX-512 / AMX CI runners (currently self-skip on
  unsupported hosts), `no_std` feature matrix, committed criterion baselines.
  Partial delivered (2026-06-12): local AVX2 Criterion baseline refreshed with
  packed4 COW unpack and unrolled complex `mul_assign` rows; runner self-check
  covered 48 rows. Dedicated AVX-512/AMX runners remain open.
- [x] [patch] Stage C1: `SveArch` callable fallback (stub removal) — delivered
  2026-06-13 as a value-preserving 512-bit-shape emulated backend for f32/f64.
- [x] [minor] Stage C1: `SveArch` public marker + property coverage —
  delivered 2026-06-13 by re-exporting it from `hermes-simd` and adding it to
  the host-independent kernel property suite.
- [x] [patch] Document the SIMD(hermes) vs MIMD(moirai) vs GPU(hephaestus: wgpu + CUDA)
  boundary in README so consumers compose the three deliberately. Delivered
  2026-06-12: README defines Hermes as the synchronous, slice-oriented SIMD
  substrate; Moirai owns thread-level partitioning; Hephaestus owns GPU
  resource lifetimes and device-resident kernels.

## External reference audits <a id="external-reference-audits"></a>

- **[patch] Highway comparison audit** (2026-06-14): audited `https://github.com/NikoMalik/highway.git` at … — `0984271e74db124cf5e200de542e745348eb0b9e`
- **[patch] NumKong comparison audit** (2026-06-17): audited `https://github.com/ashvardanian/NumKong` and recorded Hermes-native …
- **[minor] Target-token forced dispatch**: add a Hermes `TargetId` and `dispatch_to`-style test/benchmark surface that checks CPU …
- **[minor] Safe one-vector slice wrappers**: add bounds-checked and alignment-checked wrappers over `load_aligned` …
- **[arch] SSE2 backend feasibility ADR** (delivered 2026-06-21): evaluated a 128-bit x86_64 backend between Scalar and AVX2 …
- **[minor] Public dense facade cross-target matrix**: force every supported target available on the host and compare public dense …
- **[patch] Operation-family coverage map**: expanded the coarse Stage C2 row into per-family entries in README and this backlog. …

### Operation-family coverage map <a id="operation-family-coverage-map"></a>

Consumer admission rule: a family becomes implementation work only when an
Atlas consumer names a hot path or contract that requires it. Public APIs remain
Hermes-native, monomorphized, and backed by value-semantic tests before a row is
marked delivered.

- [x] [minor] Arithmetic: dense `sum`, `dot`, elementwise add/sub/mul/div,
  `axpy`, `axpy_rows`, `axpy_rows_batch`, sparse SpMV, and tiled GEMM/GEMV are
  present with scalar fallback and runtime dispatch.
- [x] [minor] Reductions: `sum`, `min`, `max`, `argmin`, `argmax`, `abs_sum`,
  `abs_max`, dot, masked reductions, and COW reductions are present.
- [x] [minor] Masks/select: `BitMask`, masked dense operations, `select`,
  `masked_negate`, mask round-trip property coverage, and safe target-forced
  dense conformance are present.
- [x] [minor] Memory: typestate `SimdView`, `AlignedVec`, COW promotion,
  packed4 COW unpack, safe one-vector load/store wrappers, and gather are
  present.
- [x] [minor] Shuffle/rearrange: complex adjacent-pair primitives
  (`swap_adjacent`, `dup_even`, `dup_odd`, `fmaddsub`, `fmsubadd`) and packed
  unpacking are present where consumer kernels require them.
- [x] [minor] Float-specialized: interleaved complex multiply/dot, norm,
  normalize, absolute reductions, and sqrt/abs/clamp unary strategies are
  present.

## P3 — Architecture & maintenance <a id="p3"></a>

- [patch] (2026-08-15) Reduction hierarchy cleanup: moved the multiplicative `Product` strategy from the 546-line reduction module …
- **[patch] x86 VNNI asm form** (delivered post-0.2.0): factor repeated `vpdpbssd` inline assembly into one internal instruction …
- **[arch] Per-type x86 kernel dedup** (delivered 2026-06-21; ADR 005 revised 2026-08-21): the initial build-time-generator decision …
- **[patch] SVE callable fallback**: removed `unimplemented!()` SVE `SimdKernel` methods and routed `SveArch` f32/f64 through the …
- **[minor] SVE property coverage**: `hermes-simd` re-exports `SveArch`, and `kernel_property_tests` now exercises its mask …
- **[minor] Arm SME target feasibility study**: evaluate outer-product based tiled matrix multiplication kernels for Apple M4/M5 …
- **[minor] NUMA module status** (audited 2026-06-11): `numa.rs` IS integrated — `hermes-simd::dispatcher` uses Themis topology …
- **[patch] Default provider feature policy**: every Hermes package defaults `parallel` and `mnemosyne-memory`; the default …
- **[arch] NUMA consolidation onto themis/mnemosyne** (delivered 2026-06-12): `numa.rs` detection now delegates to themis …
