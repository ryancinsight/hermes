# Core, Intrinsics, Types and facade 0.14.0 [major]

- [x] [major] Accept ADR 029 and align all requirements on the 0.14 line.
- [ ] [major] Verify the four migration archives and tags against the landed revision.

- [x] [patch] Inherit both tracing development dependencies in the versioned facade (#428).

- [x] [patch] Reproduce missed packed-panel allocation events with a Memory 0.17 observer and a 0.16 allocator. Verify the same test sees matching allocation and free events with the shared provider.
- [ ] [patch] Verify hosted gates and run the packed-panel hook test in a fresh registry consumer.

# Core 0.13.2 [patch]

- [x] [patch] Keep the published 0.13.1 facade manifest identical to main (#428).

- [x] [patch] Validate shared and exclusive view bounds against 5,600 independently enumerated layouts and reject overflowing nonempty shapes (#386).
- [x] [patch] Check row, column, diagonal, batch and SIMD projections including empty axes and trailing storage (#385, #387).
- [ ] [patch] Verify hosted checks after the example migration lands, then check the published Core archive when authorized.

# Core and Intrinsics 0.13.1 [patch]

- [x] [patch] Reproduce eleven missing imports from packaged Core and verify the distinct trait identities with a versioned reverse dependency (#423).
- [x] [patch] Transfer all twelve scalar examples to Intrinsics and execute the tensor storage assertion. Keep the Core trait surface unchanged.
- [ ] [patch] Confirm hosted checks, publication receipts and both registry archive suites. Verify the documentation links once both versions are live.

# Checklist — 0.12.0 Eunomia 0.13 provider [minor]

- [x] [minor] Require Eunomia `0.13.0` and Mnemosyne Memory `0.11.0`, and
  advance the four library manifests and internal edges to 0.12.0
  ([ADR 028](docs/adr/028-eunomia-013-provider.md)).
- [x] [patch] Fill inactive generic tail lanes with `ONE` so integer
  division never divides padding.
- [ ] [minor] Regenerate the lock from crates.io after the providers
  publish. Record exact-head CI, SemVer and four registry receipts.

## 0.11.0 runtime release [minor]

- [x] [patch] Reproduce the finite-limit failure on `0a31b244` and the
  squared-range and normalization failures on `1c6b6269`. Exercise the
  public methods on Scalar and native Apple silicon where available.
- [x] [patch] Check the owned architecture before calling the L2 kernels.
  Keep the borrowed view path and the allocation contract.
- [ ] [minor] Record exact CI, SemVer, four registry receipts and an
  external consumer in [PR #367](https://github.com/ryancinsight/hermes/pull/367).
  Carry the remaining 0.10.x qualification items into the 0.11.x line.


[Atlas v1 dependency backlog and release checklist](docs/atlas-v1-handoffs.md)


## Stable release checklist

Use the [crate and version ladder](backlog.md#hermes-stable-qualification) for
work scope. Attach a commit SHA, package versions and a run or result to each
completed box. For target-specific evidence, record the selected backend and
whether it ran natively, under emulation, or was unavailable. Carry applicable
missing evidence to the next checkpoint.

### Current baseline

- [x] Confirm the 0.10.0 runtime cohort, 0.9.0 macro package and the two private members from the registry receipts and reviewed manifests.
- [x] Reproduce the feature leak on published 0.10.0 with `cargo tree --offline -e features -i hermes-simd-core` in a fresh consumer with facade defaults disabled. Intrinsics still enables the core defaults, including `std` and `mnemosyne-memory`.
- [x] Locate the three scaled CSR tests and runnable example on the [reviewed default branch](https://github.com/ryancinsight/hermes/tree/897303871b17a22c52560749b13dddffdaa65df0). Record the landed CSR integer overflow witnesses in [#321](https://github.com/ryancinsight/hermes/pull/321).

### 0.10.x patch sprints

- [ ] **0.10.1** — Rerun [the three named tests and the example](backlog.md#M-fused-scaled-spmv) on the candidate. Record native and scalar dispatch evidence, f32/f64 values, tail coverage, empty rows and an untouched destination at zero scale.
- [ ] **0.10.2** — Deliver the scaled CSR bound, inexact-input tests and two public doctests. Record the independent dense-dot oracle disposition from [#327](https://github.com/ryancinsight/hermes/pull/327).
- [ ] **0.10.3** — Run per-format overflow controls and single-site mutants. Compare exact sparse test selectors before and after the module split.
- [ ] **0.10.4** — Verify unpack probes and Bf4/Bf8/INT4 output, scalar fallback and the i686 support decision.
- [ ] **0.10.5** — Run minimal-feature intrinsics Clippy and a fresh facade consumer. Inspect its feature graph for unexpected `std` or allocator activation. Run the MSRV and the pinned CI toolchain checks.
- [ ] **0.10.6** — Record the Eunomia/Mnemosyne/Themis/Horae versions, sources and features. Check scalar identity, allocator contracts, affinity restore/refusal and UTC report behavior.
- [ ] **0.10.7** — Account for the remaining rescue hunks, run independent report ordering and NaN fixtures, and attach the fixed-baseline throughput, allocation and machine-class evidence.
- [ ] **0.10.8** — Record Leto CSR, Apollo transform, Coeus CPU, CFDrs, Kwavers and Metis handoffs with resolved Hermes source and value assertions. Check installed behavior in addition to workspace builds.
  - [x] Qualify the Hermes side of the borrowed `u32` CSR bridge with zero-copy storage, exact f32/f64 results on Apple silicon and the scalar backend, and signed-range rejection. The standalone facade fixture used only the `std` feature.
  - [ ] Exercise this bridge from Leto's actual unsigned storage and retain its fallback for unsupported widths. Use the exact resolved Hermes artifact when recording the product output.
  - [x] Run Apollo's published [`apollo-ntt 0.13.0`](https://github.com/ryancinsight/apollo/tree/7b70b328f2bb788c321e7aa166f8300b42fb52b9/crates/apollo-ntt) with its default features against this Hermes patch in an external consumer. At lengths 64, 1,024 and 16,384, compare selected bins to a direct modular DFT and verify every residue on round-trip. Exercise Apollo's default prime and the 64-bit Goldilocks prime.
  - [x] Run [`apollo-mellin 0.15.0`](https://github.com/ryancinsight/apollo/tree/7b70b328f2bb788c321e7aa166f8300b42fb52b9/crates/apollo-mellin) with its default features in an external consumer against this Hermes patch. Compare every forward bin against a direct DFT and every inverse sample against the input at lengths 64, 128 and 257. The last two lengths exercise both Hermes interleaved dot kernels through runtime dispatch. Compare output bits with the Hermes baseline.
  - [ ] Check the remaining representative Apollo transform results and SIMD dispatch on installed Hermes artifacts.
- [ ] **0.10.9** — Pass SemVer and package rehearsal for every public crate, macro expansion fixtures, examples and book checks, and the Atlas conformance check. Resolve blockers before beta.
- [ ] **0.10.10+** — Add a checkbox per additional patch with its finding, crate, predecessor and acceptance evidence. A required compatibility break opens a new minor and triggers the same patch ladder and a downstream migration check.
- [ ] **Macros 0.9.1+** — Qualify external expansion of `runtime_dispatch` and `SparseData`, including generated crate paths and invalid input diagnostics. Record the applicable 0.9.x patch or the 0.9.0 evidence revision before joining the joint beta.

### 1.0.0 qualification

- [ ] **1.0.0-beta.1** — Freeze the reviewed scope and run a fresh consumer with the five packaged prereleases. Repeat the ADR 026 milestone and Atlas handoffs. Record the supported feature, target and MSRV matrix.
- [ ] **1.0.0-beta.2+** — For each needed beta, identify the fixes and repeat affected package and consumer checks.
- [ ] **1.0.0-rc.1 / rc.2+** — Repeat the full qualification on each exact RC. Attach required CI, safety applicability, package, differential, property, performance and independent review evidence to [Hermes's Atlas qualification entry](https://github.com/ryancinsight/atlas/blob/main/docs/parity/repositories.json).
- [ ] **1.0.0** — Verify the stable package cohort and dry runs before release. Verify registry receipts and the installed 1.0.0 consumer after release. Record the final tag, crate checksums, consumer revisions and Atlas pin.

## 0.10.4 packed unpack dispatch

- [x] Share signed INT4 dispatch and scalar tails across public entry points, and widen NEON decoding to 16 packed bytes per iteration.
- [x] Select x86-64 BF4, BF8 and F4 backends once per call using the full required ISA features. Cover source and destination boundaries, nibble order, and exact floating-point bits.
- [x] Pass 547 local workspace tests, strict workspace Clippy and x86-64 Linux and Windows compile checks. Pass Linux x86-64 `no_std` library checks with baseline and AVX-512 features.
- [x] Record paired Apple silicon timings. INT4 decode time fell 44.2% at 4 KiB and 44.1% at 64 KiB, with increases below 0.08 ns at 8 and 16 bytes.
- [ ] Pass hosted x86-64 runtime checks and review the exact PR revision. [PR #334](https://github.com/ryancinsight/hermes/pull/334)

## HERMES-MACOS-NATIVE-20261013 [patch]

- [x] Refresh the task branch from current upstream before native validation.
- [x] Fix ARM-only strict diagnostics at their source: intrinsic imports,
  lossless mask packing, result annotations, panic documentation, and test imports.
- [x] Preserve the bitmask contract `bit i = sign bit of lane i`; retain every
  value assertion and the existing property-test input domains.
- [x] Validate the standalone locked graph on aarch64 macOS, Rust 1.97.0:
  507 Nextest tests pass with zero skips; NEON capability is required and observed.
- [x] Pass workspace strict Clippy, minimal workspace/facade builds, examples,
  27 doctests, and warning-denied rustdoc. Ten existing illustrative doctest
  snippets remain ignored under the repository's current documentation policy.
- [x] Add macOS to the existing ARM CI matrix and retain the Linux status name
  and timing instrument; keep the committed 60-second native test timeout.
- [x] Compare local Hermes and Hephaestus in one consumer: native NEON and
  Metal both reduce 515 exact dyadic inputs to -37.625 without input mutation.
- [x] Prepare the verified task branch with its standalone lockfile and
  synchronized version, changelog, backlog, and audit evidence.

- [x] Pass the added hosted macOS lane at [PR #258 source](https://github.com/ryancinsight/hermes/commit/f3355f1f9728cd5dfa393d424303c910b42c228b), run `38452038170`.
- [x] Guard native-only imports with the kernel configuration predicate; pass
  strict workspace Clippy for native and generic comparison configurations.
- [x] Pass both hosted ARM lanes, including the Linux generic benchmark
  comparison, at [verified PR source](https://github.com/ryancinsight/hermes/commit/4119dda8f64cb6a2a02b221dbea996f5ffb6508d).
  [PR #258](https://github.com/ryancinsight/hermes/pull/258) records the remaining
  required merge gates; retire the completed native macOS backlog item.

## HERMES-SUBLANE-INTERLEAVE [minor] [perf] — claude/fable

- [x] Specify the sub-lane pair against the flat pair, add the constant and the
      defaults, native AVX2 and AVX-512 overrides, lane-model tests on every backend.
- [ ] PR merged without squash; Apollo consumes the ops in its planar seams.

## HS-REAL-WINDOW-INTERLEAVE-2026-09-01 [minor] [perf]

- [x] Pin validation-before-mutation, empty, full-vector, ragged-tail, scalar,
      runtime-dispatch, and allocation contracts before implementation.
- [x] Implement one generic provider kernel and runtime selector; release AVX2
      codegen has one boundary dispatch and a probe-free multiply/interleave
      loop. Two retained Criterion pairs improve at every measured size; the
      1,024-element medians fall 29.4% and 37.9%. Exact-baseline SemVer passes
      196/196 checks; Miri passes all three non-allocator contracts after the
      Windows global-allocator census is excluded from that interpreter run.
- [ ] Consume it in Apollo STFT only if two unchanged full-path comparisons
      improve while values and zero-allocation behavior remain unchanged.
- [ ] Pass exact provider/consumer local and hosted gates, complete independent
      review, and merge both repositories without squash.
## HS-REAL-COMPLEX-DOT-2026-09-01 [minor] [perf]

- [x] Pin the exact `weights.len() == 2 * real.len()` preflight, empty/ragged
      behavior, and f32/f64 scalar/native differential oracle.
- [x] Add one complex-family kernel and runtime trait method without new backend
      selection, allocation, public unsafe surface, or per-element capability
      probes; guard explicit architecture selection before the private kernel.
- [x] Compare the primitive against Apollo's materialize-plus-complex-dot shape;
      two controlled same-provider pairs improve N = 128/256 with mixed,
      sub-1% N = 64 control movement, and the first-use census proves one
      retained weight buffer instead of two buffers.
- [x] Pass provider/consumer gates and merge source head `59c89431` through PR
      #113 as `2e993503`; source hosted run `33492225619` passes every gate.
- [ ] Pass independent review and every hosted gate for documentation correction
      `e5b9e7d`, then merge PR #114 and discharge the PM lease.

## HS-COMPLEX-TRANSPOSE-2026-08-31 [minor] [perf]

- [x] Pin the pair-preserving transpose contract across every shipped backend
      and a wrong-length precondition before implementation.
- [x] Implement the allocation-free portable default and native AVX2 f32
      register network through the existing permutation role.
- [x] Measure the primitive and Apollo N=96 consumer on the unchanged pinned
      instruments; reject production promotion if either fails its baseline.
- [x] Pass 196/196 exact-baseline SemVer checks and merge source `42a0d4c`
      through PR #111 as `9ac23fa4`; hosted run `33470056453` passes x86,
      native AArch64, AVX-512 SDE, Miri, dependency, lock, documentation, and
      bounded benchmark gates.

## HS-HARDWARE-LANE-DISPATCH-2026-09-01 [minor] [perf]

- [x] Refactor exact-width dispatch so hardware selection is one implementation
      shared by the existing portable-fallback and new hardware-only entries.
- [x] Prove hardware-only absence does not invoke the kernel while existing
      portable exact-width behavior and AVX2/AArch64 selection stay unchanged.
- [x] Migrate Apollo's combine boundary: the optimized executable shrinks
      7,680 bytes. Processor-pinned timing does not establish a latency win, so
      the evidence is limited to linked code size.
- [x] Merge source `141b7e1` through PR #110 as `363c407d`; hosted run
      `33458750515` passes x86, native AArch64, AVX-512 SDE, Miri, dependency,
      lock, documentation, and bounded benchmark gates.

## HS-F16C-SCALAR-FRAME-2026-08-31 [patch] [perf]

- [x] Establish whether the `!REQUIRES_F16C` exclusion is load-bearing: it is
      not — the guard asks about `Avx2` while the framed body runs
      `ScalarArch`, which needs no feature.
- [x] Add a pinned exact-lane criterion instrument covering `F16`@8 with
      `f32`@4 and `f64`@4 controls, inside the suite's bounded budget
      (nine IDs, +5.4 s against the 300 s bound).
- [x] Measure before/after on the same probe source; landed on a repeated
      5.1–5.8% win with non-overlapping intervals and flat controls.
- [x] Run fmt, workspace clippy, nextest, and doctests; publish and open the PR.
- [x] Gate benchmark registration on exact-lane capability so unsupported
      hosts skip the case before timing rather than panic.
- [x] Resolve the new CHANGELOG item reference and rerun the affected host and
      AArch64 compile plus benchmark-smoke gates.
- [x] Obtain exact-head review, merge PR #108, and discharge the takeover
      lease.

## HS-EXACT-PROCESSOR-BINDING-2026-08-31 [minor] [arch]

- [x] Record ADR 021 with the processor identity, thread-affine lifetime,
      processor-group, error, restoration, and cross-target contracts.
- [x] Implement the typed index and non-Send RAII guard without allocation or
      a compatibility surface; re-export through the Hermes facade.
- [x] Cover exact bind/current/restore and invalid-no-mutation behavior on
      Windows; cover explicit unsupported behavior and cross-target builds.
- [x] Run host/AArch64 warning-denied gates, doctests, Rustdoc, SemVer, and
      standalone-lock verification.
- [ ] Obtain independent exact-head review, merge the provider increment, and
      migrate Apollo before closing the consumer blocker.

## Shared Themis affinity

- [x] Require the published Themis 0.11.6 package and lock the matching provider revision.
- [x] Route exact processor queries and binding on Linux and Windows through Themis. Keep the Windows NUMA coverage policy in Hermes and compute coverage from Themis readback.
- [x] Compare applied and restored affinities by value. Cover Linux nested refusal, Windows inactive-group refusal, and idempotent explicit restoration.
- [ ] Verify Linux and Windows hosted affinity behavior and minimal library builds.

## HS-AVX512-EVIDENCE-STANDARD-2026-08-31 [arch]

- [ ] Unowned. Filed for an integrator to rule on; deliberately not executed by
      the session that filed it.

## HS-NO-STD-PACKED-MASK-IMPORTS-2026-08-29 [patch]

- [x] Restore only the missing `alloc::Box` and `vec!` imports.
- [x] Run warning-denied `no_std` check, all-feature Clippy, formatting, and
      diff checks; commit and discharge the lease.

## HS-GEMM-PANEL-REUSE-2026-08-29 [patch] [perf]

- [ ] Record the current packed-path provider allocation/free count and the
      pinned 256/512 timing baseline before production editing.
- [ ] Add bounded per-thread panel reuse without duplicating the pack/kernel
      loop or changing the no-std path.
- [ ] Prove exact values, warm reuse, one-time growth, bounded retention,
      oversized fallback, and thread-exit release with provider hooks.
- [ ] Run focused and workspace gates, two paired Criterion comparisons, docs,
      and an independent review before publish and merge.

## HS-SPMV-GATHER-PREFETCH-2026-08-29 [patch] [perf]

- [x] Reconcile, instrument, measure, reject the unproven prefetch candidate,
      and restore production source exactly at provider `335c3f8`.
- [x] Complete local gates and independent GREEN review; PR #104 merged as
      `232d167`, and hosted run `33273062108` passed every job. Lease discharged.

## HS-REDUCTION-UNROLL-2026-08-29 [patch] [perf]

- [x] Reconcile the generic reduction body, backend unroll contract, existing
      dense instruments, numerical-order guarantees, and current host capability.
- [x] Add one same-binary, value-gated four-versus-eight accumulator instrument
      without changing established workloads or timed regions.
- [x] Run two bounded cache-resident f32/f64 sum/dot measurements; the candidate
      failed the repeated-win gate before exact-codegen qualification.
- [x] Retain only a repeatable material correction with generic differential and
      boundary coverage; otherwise delete the candidate and record rejection.
- [x] Run the exact host Clippy, 523-test Nextest, doctest, Rustdoc, formatting,
      diff, and standalone-lock gates; cross-target and independent source
      review are unaffected because the rejected candidate leaves no code.
- [ ] Publish and merge the compact measurement record, then continue with the
      next measured gap.

## HS-TRANSPOSE-NETWORKS-2026-08-27 [patch]

- [x] Reconcile the default and existing native transpose contracts, target
      features, callers, and f32/f64 test coverage for all four backends.
- [x] Add one focused instrument whose explicit backend rows compare native
      and forced-generic builds before retaining any network.
- [x] Implement canonical register networks only where two bounded runs and
      exact assembly show a repeatable win without a scalar bounce.
- [x] Extend index-coded reference and involution properties across f32/f64,
      including host-independent compile coverage for unavailable ISAs.
- [x] Run focused, release, all-target, cross-target, docs, and SemVer gates;
      synchronize evidence, and obtain an independent judge verdict.
- [x] Publish PR #94, collect exact hosted verification, and merge.

## HS-F16-DISPATCH-PROBE-HOIST-2026-08-27 [minor]

- [x] Record the current F16 AVX2 codegen and controlled runtime baseline,
      including the probe/call count inside an unchanged arithmetic kernel.
- [x] Select the narrowest dispatch-boundary design that preserves the AVX2
      f32/f64 route and F16 software fallback on hosts without F16C.
- [x] Implement one F16C target-feature entry with probe-free lane operations;
      add boundary, differential, and no-std coverage.
- [x] Re-run exact codegen, two unchanged benchmark comparisons, focused and
      workspace gates, docs, SemVer, and independent artifact review.
- [x] Publish and merge PR #95; carry its stale AArch64 F16 lane-oracle
      correction in the next exact-diff delivery.

## HS-MASKED-TAIL-PARTIAL-LOAD-2026-08-27 [minor]

- [x] Reconcile full-width masked contracts, every dispatch-tail caller, scalar
      and backend implementations, governing ADRs, and current conformance.
- [x] Record the exact short-tail baseline, allocation/stack mechanism, and
      emitted code before changing production behavior.
- [x] Add one partial masked seam whose inactive lanes are never dereferenced;
      route all applicable tails without duplicating operation logic.
- [x] Add generic value, boundary, adversarial guard-page where supported, and
      no-call/no-overwrite coverage across shipped backends.
- [x] Re-run unchanged benchmarks, codegen, focused/full/cross-target/docs/
      SemVer gates, obtain an independent artifact verdict, publish, and merge.
      Merged as PR #96 (`eb4058a`). Hosted AVX-512/NEON *runtime* confirmation
      is the recorded residual on the board item, not an open step here.

## HS-SPMV-SHORT-ROW-MASKED-2026-08-27 [patch] [arch]

- [x] Reconcile CSR and DenseWithMask short-row/tail behavior, existing sparse
      benchmark coverage, and the merged active-prefix memory seam.
- [x] Record ADR 019 and assign each SpMV format implementation to one leaf
      module before retaining the dense-tail correction.
- [x] Record exact scalar baselines for representative narrow-band regimes and
      inspect the current short-row code generation.
- [x] Implement only measured single-vector candidates and add generic
      differential, boundary, and invalid-input coverage.
- [x] Re-run unchanged measurements, codegen, focused/full/cross-target/docs
      gates, obtain independent review, publish, and merge. Merged as PR #97
      (`6382336`); the format-owned leaf modules and ADR 019 are in the tree.

## HS-ARGEXTREMA-ONE-PASS-2026-08-27 [patch]

- [x] Reconcile the public empty, NaN, first-tie, signed-zero, and generic
      scalar contracts with the current two-pass implementation and benchmark.
- [x] Add a same-binary, value-gated one-pass candidate to the existing dense
      instrument and inspect its exact AVX2 code generation.
- [x] Run two unchanged bounded measurements across cache-resident and
      bandwidth-bound sizes; retain only a repeatable net improvement.
- [x] Reject the regressing candidate and remove the experimental benchmark
      code without changing the production path or its value coverage.
- [x] Run exact-diff and full affected gates, synchronize evidence, obtain an
      independent judge verdict, publish, merge, and continue.

## HS-EXACT-LANE-DISPATCH-2026-08-27 [minor] [arch]

- [x] Reconcile Apollo's four-lane contract with ADRs 016/017, current backend
      lane counts, forced-target helpers, and the generated widest dispatcher.
- [x] Record ADR 018 and implement one exact-lane entry without changing
      widest-native dispatch or adding fixed-vector aliases.
- [x] Add host-independent value and no-call tests plus x86/AArch64 selection
      coverage under `#![forbid(unsafe_code)]`.
- [x] Inspect optimized codegen, run focused/full/cross-target/SemVer gates,
      and synchronize audit and changelog evidence.
- [x] Obtain an independent judge verdict covering exact-width filtering,
      absence semantics, widest-dispatch preservation, and target-feature
      safety.
- [x] Commit, publish, and collect hosted verification before consumer
      migration. Published and merged; `vectorize_lanes` is live and consumer
      migration has since happened — apollo's four-lane entry points and
      HS-SCALAR-FALLBACK-FRAME-2026-08-30 both build on this ladder.

## HS-NATIVE-CAST-THROUGHPUT-2026-08-27 [minor]

- [x] Reconcile the public equal-lane cast contract, Eunomia `CastFrom`
      semantics, current stack/scalar mechanism, and native Fearless SIMD 0.7
      conversion surface.
- [x] Add an input-sensitive f32/i32 same-binary comparison for public Hermes,
      a backend-native route, and precise Fearless SIMD at equal native widths.
- [x] Run two unchanged bounded measurements and inspect exact AVX2 code
      generation; implement only if the deficit and stack mechanism repeat.
- [x] Preserve finite, boundary, NaN, and infinity semantics across affected
      backends without changing the public API or allocating.
- [x] Run exact-diff and affected full gates, synchronize evidence, obtain an
      independent judge verdict, commit, publish, collect hosted verification,
      merge, and continue.

## HS-CI-RUNNER-CLASS-SELECTION-2026-08-27 [patch]

- [x] Reproduce the escaped generic-default configuration failure independently
      of AVX-512 runner capability.
- [x] Compile the generic-default SIMD configuration on every x86 verification
      runner without executing unsupported instructions.
- [x] Prove the gate fails when the escaped import defect is reintroduced and
      passes on the corrected tree.
- [x] Validate workflow syntax, run the exact local gate, publish, merge, and
      collect hosted verification.

## HS-PACKED-MASK-SHAPE-SAFETY-2026-08-27 [patch]

- [x] Reconcile the merged packed-mask representation, public extraction
      contracts, raw DenseWithMask operation boundaries, logical shape, and
      current sparse value-semantic coverage.
- [x] Record the unchanged sparse benchmark baseline and exact AVX2 loop before
      changing production code.
- [x] Enforce release-safe public extraction and exact overflow-safe matrix
      validation, with one pre-loop validation boundary and private
      prevalidated loop extraction.
- [x] Add debug/release boundary, adversarial shape, and dense-reference tests;
      re-run the unchanged benchmark and inspect exact code generation.
- [ ] Run exact-diff and affected full gates, synchronize evidence, obtain an
      independent judge verdict, commit, publish, collect hosted verification,
      merge, and continue.

## HS-NATIVE-COMPARISON-MASK-2026-08-27 [patch]

- [x] Reconcile the recorded stack round-trip, current `Vector`/`Mask` public
      surface, native backend conversion seam, existing comparison conformance,
      and Fearless SIMD 0.7 mask route.
- [x] Add one generic input-sensitive f32/f64 equality-mask comparison for the
      current public route, direct backend route, and Fearless SIMD without
      changing existing benchmark groups.
- [x] Run two unchanged bounded measurements and inspect exact code generation;
      implement only if the current/direct deficit is repeatable and the stack
      mechanism is visible.
- [x] Route all six public comparison-mask methods natively and extend generic
      backend coverage, including NaN behavior, without changing the API.
- [x] Run exact-diff and affected full gates, synchronize evidence, commit,
      publish, collect hosted verification, and merge PR #84 as `6efa67b`.

## HS-DISPATCH-CACHE-THROUGHPUT-2026-08-27 [patch]

- [x] Reconcile current main, PR #80's disjoint AVX2 interleave change, and the
      current Fearless SIMD, Archmage, simd-abstraction, Simdeez, and
      simply_simd dispatch/cache designs from authoritative sources.
- [x] Add one input-sensitive f32/f64 dispatch-only group without changing any
      established workload, timed region, or dependency.
- [x] Assert equal selected lane counts, then run two unchanged bounded
      Criterion measurements and inspect exact emitted dispatch code.
- [x] Reject a production correction: exact assembly exposes three Hermes
      feature-cache loads, but neither precision has a repeatable disjoint
      deficit across both runs, so an added atomic or indirect call fails the
      acceptance oracle.
- [x] Run exact-diff and affected full gates, synchronize evidence, commit,
      publish, collect hosted verification, and merge PR #82 as `99910ad`.

## HS-PULP-LANE-THROUGHPUT-2026-08-27 [patch]

- [x] Verify the current Pulp, Fearless SIMD, `wide`, Macerator, and
      `std::simd` capability/dispatch constraints from their authoritative
      documentation and select only same-binary comparators.
- [x] Evaluate one generic Pulp row in the unchanged planar f32/f64 instrument,
      assert native-width and scalar-oracle parity before timing, and remove the
      row when dependency policy rejects its transitive closure.
- [x] Run exact AVX2 code generation plus two bounded unchanged measurements;
      implement only a stable provider-owned correction.
- [x] Synchronize the gap audit, README, ADR 017, changelog, and item state;
      exact-head local and hosted gates passed; PR #79 merged as `3c548015`.

## HS-CAPABILITY-LOAD-THROUGHPUT-2026-08-27 [patch]

- [x] Reconcile the accepted capability model, the existing checked/view/direct
      diagnostic, Fearless SIMD 0.7's capability-bound slice load, and current
      first-party consumer call sites.
- [x] Add the minimal capability-scoped checked load and backend-generic value,
      short-input, and unsupported-construction coverage.
- [x] Extend the existing diagnostic without changing its inputs, timed region,
      or reference oracle; inspect exact AVX2 codegen before reading timing.
- [x] Run two bounded same-binary measurements. Reject the API unchanged: it
      removes support probes but retains five bounds/panic branches and misses
      the direct/view ceiling for the short-loop regime.
- [x] Synchronize ADR 017, the README, and gap audit; confirm the changelog is
      unaffected because no production or benchmark change survives.
- [x] Run exact-diff formatting and whitespace gates and publish draft PR #77.
- [x] Collect hosted verification and merge PR #77 as `c3d1b67`.

## HS-FEARLESS-COMPLEX-REG-THROUGHPUT-2026-08-27 [patch]

- [x] Reconcile current main, open PRs, hosted gates, governing ADRs, and the
      Fearless 0.7 public operation surface.
- [x] Generalize the interleaved butterfly instrument over f32/f64 without
      cloning the scalar, provider, or benchmark paths.
- [x] Compare `ComplexReg`, the raw Hermes vector recipe, and Fearless's
      deinterleave/planar/reinterleave route at equal native width, workload,
      and addresses; assert scalar semantics before timing.
- [x] Run two bounded Criterion measurements and inspect exact AVX2 codegen;
      model a non-obvious loop when instruction counts do not settle it.
- [x] Implement only a stable provider-owned correction, or record why the
      measurement rejects one.
- [x] Run exact-diff gates, synchronize documentation, commit, publish, collect
      the full hosted matrix, and merge PR #76 as `ba32b8c`.

## HS-FEARLESS-PERMUTE-THROUGHPUT-2026-08-26 [patch]

- [x] Re-audit Fearless-only capability families against current Hermes
      consumers and retain non-gaps without live contracts.
- [x] Add one generic f32/f64 same-address comparison for interleave and
      deinterleave without cloning the scalar or provider paths; retain reverse
      in the Hermes-native suite because Fearless has no matching operation.
- [x] Assert lane-order semantics against an analytical oracle before timing.
- [x] Run the bounded Criterion comparison and inspect codegen for every
      non-overlapping Hermes deficit.
- [x] Implement and verify any provider-owned correction justified by the
      measurement; otherwise record the evidence limit.
- [x] Run the exact-diff gates, synchronize evidence, commit, publish, and merge.

## HS-FEARLESS-F32-THROUGHPUT-2026-08-26 [patch]

- [x] Confirm the official `fearless_simd` release remains 0.7.0 and its main
      revision remains `3ac40f9a`.
- [x] Re-run the committed f64 comparison from clean current Hermes main.
- [x] Generalize the planar benchmark over the current f32/f64 lane contract
      without duplicating the kernel or benchmark body.
- [x] Compare f32 medians and 95% confidence intervals in the same binary and
      inspect codegen if Hermes and `fearless_simd` do not overlap.
- [x] Adjudicate provider ownership: pinned intervals overlap and the AVX2 hot
      loops have equivalent instruction classes, so no production correction is
      justified by this measurement.
- [x] Run formatting, Clippy, focused tests, bench smoke, bounded timing,
      doctests, Rustdoc, and the exact-diff review before delivery.

## HS-LANE-THROUGHPUT-2026-08-25 [arch]

- [x] Reconcile Apollo's seven-variant same-binary evidence with the current
  Hermes provider and claim the upstream item.
- [x] Measure a consumer-shaped interleaved complex kernel through
  `SimdView`/`SimdChunks` against direct Hermes facets and `fearless_simd`
  in one bounded binary.
- [x] Inspect the emitted inner loops and locate every residual instruction,
  branch, call, spill, and bounds check absent from the reference.
- [x] Record the selected lane contract and rejected alternative in ADR 017.
- [x] Implement the minimal provider-owned correction with differential,
  property, and adversarial boundary coverage.
- [x] Re-run the Apollo power-of-two matrix and allocation census at the exact
  provider revision; Apollo PR 120 (`e3bdd7c3`) pins `4abbde8f`, passes the
  exact-Git all-target check and six batched analytical tests, and retains zero
  transient allocations on the complex path.
- [x] Pass focused Nextest, doctest, Clippy, Rustdoc, benchmark, SemVer
  classification, AArch64 compile, and release gates before the provider
  commit.
- [x] Complete exact-commit Miri, cross-target, SemVer, and ADR-index review,
  then integrate provider PR 68 as merge commit `ae4e8efa`.

## ATLAS-HERMES-ROOT-CLEANUP [patch]

- [x] Move generated benchmark baseline and result files under `benchmarks/`;
      update the benchmark runner and active documentation references.
- [x] Exact-head conformance scan: Hermes `root_sprawl` 2 → 0.

## ATLAS-ORPHAN-MODULES-096-HERMES — provider cleanup

- [x] Confirm `crates/hermes-simd-core/src/tensor/mut_view.rs` is unreachable
      from every Cargo target root and has no textual consumer; the direct
      detector returns `hermes_orphan_modules=0` after the deletion.
- [x] Delete the unreachable duplicate without touching peer-owned Hermes files.
- [x] Run the direct orphan detector plus provider format, locked check,
      warning-denied Clippy, focused Nextest, doctests, and Rustdoc gates.
      The exact hosted matrix also passes Miri, cross-compilation, ARM NEON,
      Intel SDE, bounded benchmark budgets, and supply-chain checks in
      `31819198076`.
- [x] Commit and push the provider increment; Atlas records the merged
      provider head. The current docs-only closure does not stage the
      peer-owned `Cargo.lock`.

## HS-429 [minor] — real AVX-512/AMX silicon for performance evidence

- [ ] Draft `test-avx512-hosted`: GitHub-hosted x86, machine-class record,
      AVX-512 asserted and benchmarked only when the host silicon has it.
- [ ] Keep `test-avx512-sde` and `[profile.sde]` as the deterministic semantic
      gate (hosted x86 is heterogeneous, so SDE is no longer redundant).
- [ ] Coverage step asserts `scalar,avx2` plus `avx512` when present, without
      the emulator; absence prints as NOT COVERED, never silence.
- [ ] Capture the `avx512-native` Criterion permute baseline and the
      generic-default A/B compare on a host with AVX-512.
- [ ] Adjudicate the AVX-512 permute rows (closes HS-430's AVX-512 half).

## HS-433 [patch] — structured AMX downgrade event

- [x] Replace the debug-only stderr diagnostic with one release-visible
      subscriber-owned `tracing` event carrying the routing fields.
- [x] Keep the facade no-std-capable with `tracing` default features disabled;
      enable `tracing/std` only through the facade's existing `std` feature.
- [x] Remove the unsound no-std global `Cell`/`Sync` substitute and make
      no-std AMX sessions reject safely.
- [x] Add ADR 012, changelog coverage, and a subscriber-backed value-semantic
      event test.
- [x] Run the merged provider hosted gate and full Hermes package verification.
      Exact merged-head run `31819198076` passes format, Clippy, host coverage,
      464-test nextest, doctests, examples, docs, no-std, benchmark budgets,
      Miri, cross-compile, ARM NEON, Intel SDE, and supply-chain checks.

## HS-432 [patch] — push benchmark-budget coverage

- [x] Run the benchmark-budget job on push, pull request, and manual dispatch.
- [x] Keep the 60-second smoke pass on every event and the 300-second
      canonical measurements on pull requests and manual runs.
- [x] Preserve the existing timeout, locked commands, target inventory, and
      benchmark workloads.
- [x] Validate the workflow and PM acceptance record through exact hosted run
      `31819198076`; the benchmark-budget job passes its compile, 60-second
      smoke, and bounded canonical benchmark steps.

## HS-427 [minor] — native permute overrides

- [x] AVX-512 f32/f64: reverse via `vpermxvar`, interleave/deinterleave via
      `vpermi2ps`/`vpermi2pd` over the flat `a || b` index space.
- [x] NEON f32/f64: `rev64`+`ext`, `zip1`/`zip2`, `uzp1`/`uzp2` — whole-register
      at 128-bit width, so they are the flat operations directly.
- [x] Correctness via the unchanged HS-424 differential and round-trip tests on
      the SDE and aarch64 runners.
- [x] Commit `benches/permute.rs` as the regression baseline, sized inside the
      committed per-binary runtime budget.
- [x] Measure AVX2 override versus generic default on a quiet host
      (`#[cfg(any())]` gate plus criterion save/compare baselines).
- [x] Act on the measurement: remove AVX2 interleave/deinterleave (37%
      regression), keep AVX2 reverse (10.4% faster at 1024 f32).
- [x] Add the bounded native-NEON A/B gate for HS-430: save the native
      `permute` baseline, rebuild with the explicit generic-default benchmark
      configuration, and compare the identical rows on the aarch64 runner.
- [x] Collect and adjudicate the hosted aarch64 result: `reverse` is neutral on
      both f32/f64 rows and its NEON overrides are deleted; large f32
      `interleave` and `deinterleave` improve 1.27% and 1.40% respectively and
      remain. Small rows are within Criterion's noise threshold.
- [ ] Measure AVX-512 when a hosted runner with the silicon appears (the
      `test-avx512-hosted` permute A/B); SDE remains semantic evidence only.
- [ ] Measure AMX before/after if a runner kernel admits XTILEDATA
      (HS-438 watchpoint).

## HS-424 [minor] — cross-lane permute family

- [x] Add `reverse`, `interleave`, `deinterleave` as defaulted `SimdKernel`
      methods so no backend impl changes.
- [x] Specify all three on the flat lane sequence and document why x86
      `unpack`/`permute_ps` (per-128-bit-half) are not drop-in overrides.
- [x] Override `reverse` natively on AVX2 f32 (`vpermps`) and f64 (`vpermpd`).
- [x] Test against an external slice reference, not lane arithmetic mirroring
      the implementation, across Scalar/SveArch/AVX2 for f32 and f64.
- [x] Cover both algebraic identities: `reverse∘reverse == id` and
      `deinterleave∘interleave == id`.
- [x] Confirm the new assertions are non-vacuous by deliberately breaking the
      AVX2 index vector and observing the expected failure.
- [x] Native AVX-512/NEON overlays and flat `interleave`/`deinterleave`
      overrides — HS-427, correctness verified on SDE and aarch64. Neutral
      NEON `reverse` overrides were removed after the HS-430 measurement.
- [ ] Measure the remaining AVX-512 overrides — HS-430/HS-429; performance
      evidence is separate from semantic coverage. The HS-429
      `test-avx512-hosted` job carries the measurement path.

## HS-422 [minor] — scatter seam

- [x] Add `generic_scatter` / `generic_scatter_masked` helpers over the
      workspace `IndexVector` layout invariant, const-asserted at the helper.
- [x] Add `SimdKernel::scatter` / `scatter_masked` as defaulted methods so no
      existing backend impl changes.
- [x] Override both with native `vscatterdps`/`vscatterdpd` on AVX-512 f32/f64.
- [x] Expose `SimdView::scatter` in a `view/scatter.rs` leaf module mirroring
      `view/gather.rs`; validate every index before any write.
- [x] Route the final partial vector through `scatter_masked`, not a scalar tail.
- [x] Cover per-backend differential equality, the gather∘scatter round-trip
      identity, duplicate-index last-writer-wins, and both error contracts.
- [x] Validate native AVX-512 execution. Delivered by HS-428 (the SDE job,
      which stays the deterministic semantic gate); HS-429's
      `test-avx512-hosted` job executes the scatter property, round-trip,
      duplicate-index, and error-contract tests against the
      `vscatterdps`/`vscatterdpd` override natively when the hosted x86
      runner carries AVX-512.

## HS-421 [arch] — native AVX-512 BF16 tile dispatch

- [x] Keep `avx512f,avx512bw,avx512vl` as the conversion/FMA fallback
      capability and add a distinct `avx512bf16` runtime capability SSOT.
- [x] Execute native `DPBF16PS` only after the exact BF16 probe; preserve the
      existing scalar/conversion fallback on unsupported hosts.
- [x] Preserve the `Bf16 × Bf16 → F32` and `C += A·B` contracts with a nonzero
      accumulation differential test.
- [ ] Validate native execution and benchmark speedup on a hosted AVX-512 BF16
      runner; ordinary CI continues to skip capability-specific execution.

## HS-416 [patch] — generic reduction and broader view tails

> Native SVE remains a separate blocked architecture item: stable Rust cannot
> express Hermes' scalable native vector contract yet. `SveArch` is emulated;
> its hardware probe is informational and never gates the emulated backend.

- [x] Route generic `Sum`/`Min`/`Max` partial vectors through the initialized
      provider-local masked reduction seam.
- [x] Consolidate `SimdView::sum` onto `reduce(Sum)` as the reduction SSOT.
- [x] Replace scalar tails in masked add/multiply/FMA, elementwise multiply,
      and generic `zip_into` with leading-mask buffered provider operations.
- [x] Preserve Eunomia generic min/max NaN and signed-zero semantics.
- [x] Add odd-length differential coverage for reductions and view kernels.
- [x] Route transposed GEMV column tails through initialized local lane buffers
      and the provider-owned masked-FMA seam; cover non-dyadic f32 tolerance.
- [x] Route dense dot-product tails through initialized local lane buffers and
      the provider-owned masked-FMA seam; cover odd non-dyadic f32 inputs.
- [x] Route `SimdView::zip_reduce(Dot)` pairwise tails through two initialized
      local lane buffers and the generic masked reduction seam; retain the
      scalar contract for non-opted-in multiplicative operations.
- [x] Route mutable `SimdView::transform_in_place` tails through initialized
      operand/result buffers and the generic `ElementOp` vector seam; cover
      forced emulated-SVE odd-length mutation.
- [ ] Re-run the full clean-worktree Hermes package gate after unrelated
      Cargo.lock/overlay dirt is reconciled.


## HS-415 [patch] — masked popcount tails

- [x] Route single-input popcount tails through `masked_sum_reduce`.
- [x] Route shared binary popcount tails through the same masked sum seam.
- [x] Initialize source lane buffers before blend-based full-width loads.
- [x] Cover multiple tail widths and integer bitwise combinations.
- [x] Preserve generic sum/min/max and unrelated view tails as open follow-ups.
- [ ] Re-run the full clean-worktree Hermes package gate after unrelated
      Cargo.lock/overlay dirt is reconciled.


## HS-414 [patch] — masked absolute-reduction tails

- [x] Opt `AbsSum` and `AbsMax` into the generic masked-tail reduction seam.
- [x] Copy only live tail elements into an initialized provider-local lane buffer.
- [x] Apply the absolute transform before merging inactive lanes with the
      reduction identity.
- [x] Preserve generic sum/min/max and other reduction tails as open follow-ups.
- [ ] Re-run the full clean-worktree Hermes package gate after unrelated
      Cargo.lock/overlay dirt is reconciled.


## HS-413 [patch] — masked row-update tails

- [x] Route `axpy_rows` partial vectors through `SimdKernel::masked_fmadd`.
- [x] Route `axpy_rows_batch` partial vectors through masked fused arithmetic
      while preserving depth accumulation order.
- [x] Keep both helpers sound for AVX2 blend-based masks with fully initialized
      provider-local lane buffers and exact live-tail writeback.
- [x] Cover non-dyadic f32 row and depth-batched tail semantics.
- [x] Preserve reductions, views, and other hot-kernel scalar tails as open.
- [ ] Re-run the full clean-worktree Hermes package gate after unrelated
      Cargo.lock/overlay dirt is reconciled.


**Target: Unreleased** · Strategy: [backlog.md](backlog.md) · Gap register: [gap_audit.md](gap_audit.md) · Phase: Execution

## HS-412 [patch] — masked fused AXPY-mul tail boundary

- [x] Route the final partial `axpy_mul` vector through
      `SimdKernel::masked_fmadd` after register scaling.
- [x] Keep the helper sound for AVX2 blend-based masked arithmetic by copying
      only live tail elements into fully initialized provider-local lane buffers.
- [x] Cover f32/f64 partial lengths and f32 fused-operation-order semantics.
- [x] Preserve the broader scalar-tail gap as open for separate kernels.
- [ ] Re-run the full clean-worktree Hermes package gate after the existing
      Cargo.lock/overlay dirt is reconciled.

## HS-411 [patch] — masked scale tail boundary

- [x] Route the final partial `scale` vector through `SimdKernel::masked_mul`.
- [x] Keep the helper sound for AVX2 blend-based masked arithmetic by copying
      only live tail elements into fully initialized provider-local lane buffers.
- [x] Cover f32/f64 partial lengths through the public scale facade.
- [x] Preserve the broader scalar-tail gap as open for separate kernels.
- [ ] Re-run the full clean-worktree Hermes package gate after the existing
      Cargo.lock/overlay dirt is reconciled.

## HS-410 [patch] — masked AXPY tail boundary

- [x] Route the final partial `axpy` vector through `SimdKernel::masked_fmadd`.
- [x] Keep the helper sound for AVX2 blend-based masked loads by copying only
      live tail elements into fully initialized provider-local lane buffers.
- [x] Cover f32/f64 tail sizes and add an f32 non-dyadic fused-operation-order regression.
- [x] Preserve the broader scalar-tail gap as open for separate kernels.
- [ ] Re-run the full clean-worktree Hermes package gate after the existing
      Cargo.lock/overlay dirt is reconciled.

## HS-409 [minor] — fused ternary AXPY provider facade

- [x] Add `SimdOps::axpy_mul` and the public `axpy_mul` facade.
- [x] Reuse the existing runtime-dispatch and `SimdKernel::mul`/`fmadd`
      seams; do not add a parallel SIMD abstraction or package.
- [x] Cover f32/f64 public-facade values, tails, and exact length errors.
- [ ] Adopt the provider facade in Kwavers after its consumer tree and lock
      are free; this remains a separate downstream increment.

## 0.10.6 provider and allocator qualification

- [x] Verify one resolved source each for Eunomia 0.12.1 (registry), Mnemosyne 0.10.2 (`e14d388d`), Themis 0.11.5 (`ec424230`), and Horae civil time 0.1.0 (`4679ae3a`). Run the Horae UTC timestamp test on the standalone lock.
- [x] Use backend resize for equal alignment and the shared copy path for alignment changes. Exercise growth, shrinkage, realignment in both directions, and prefix preservation.
- [x] Compare a standalone consumer using the global allocator on Apple silicon against main `df17ae7be972`. Nine alternating process pairs with 101 samples per case measured a median 1 MiB → 512 KiB shrink of 7.79 µs → 84 ns. The candidate resized in place in every sample for this workload.
- [x] Publish Themis 0.11.6 with allocation-free set binding. The Hermes migration and its hosted checks are tracked under [Shared Themis affinity](#shared-themis-affinity). [Themis release](https://github.com/ryancinsight/themis/pull/163)
- [ ] Verify hosted checks on the exact allocator PR head.

## HERMES-MNEMOSYNE-PACKAGE-1 [patch] — Owner: Codex

- [x] Bind `mnemosyne` to package `mnemosyne-memory` 0.6.0.
- [x] Refresh dependency resolution and pass the focused core check.

## HERMES-THEMIS-PACKAGE-1 [patch] — Owner: Codex

- [x] Bind `themis` to package `themis-topology` 0.10.1.
- [x] Refresh dependency resolution and pass focused gates.
- [x] Merge before rerunning dependent Hephaestus provider CI.

## HS-403 [patch] — deterministic extrema and benchmark budgets (Owner: Codex `/root`)

- [x] Reject NaN-containing extrema inputs and return the first matching slice
      value.
- [x] Add NaN-position and signed-zero value-semantic regressions.
- [x] Remove unreachable unchecked dispatch branches.
- [x] Add metadata-derived, precompiled 60-second smoke budgets for every
      workspace Criterion target, plus 300-second full-run budgets for the
      changed canonical dense and SIMD instruments under a 30-minute job cap.
- [x] Preserve one SIMD benchmark binary and all 60 SIMD IDs while separating
      sum, full-precision dot, and reduced-precision dot registration by SRP.
- [x] Preserve all 48 dense-suite IDs while replacing Criterion's emergent
      linear iteration multiplier with flat sampling at Criterion's 10-sample
      floor, 100 ms warm-up, and 500 ms measurement budgets.
- [x] Pass direct rustfmt and code-bearing exact-head hosted CI at `0487bbd`
      (run `29963673513`): x86 gates, AArch64 runtime, cross-compile, Miri,
      cargo-deny, CodeRabbit, and Greptile are green. Benchmark evidence:
      2m04s compile, 3m19s all-target smoke, 3m18s scoped full timing, and
      9m00s total job time.

## 0.10.7 benchmark report and dense test split

- [x] Parse each report parameter once, share borrowed row and key data across reporting and regression, and copy only failure keys that outlive the input.
- [x] Check numeric, text and absent parameter order, exact NaN sign fixtures, and duplicate row stability independently of the comparator implementation.
- [x] Move the last three rescue dispatch tests. Preserve all 26 test leaf names and the dense test binary ID.
- [x] Compare identical 16,384-row fixtures on Apple silicon in nine alternating baseline/candidate process pairs at `df17ae7be972` and the sprint candidate. Markdown, baseline JSON and regression output match byte-for-byte. Markdown rendering fell from 10.94 ms to 3.93 ms, and timed comparison fell from 5.78 ms to 4.18 ms.
- [ ] Run hosted CI, then close the rescue and report-oracle items.
- [ ] Record paired sparse, complex and lane throughput with warmed allocation evidence as required by the release ladder. This change measures reporting and regression only.

## HS-402 [patch] — Eunomia 0.6 lock convergence (Owner: Codex)

- [x] Regenerate the provider lock through Cargo against merged Eunomia 0.6.
- [x] Pass format, all-target/all-feature warning-denied Clippy, Nextest
      (388/388), doctests (18/18 runnable), rustdoc, and dependency-identity
      checks.
- [x] Publish and merge Hermes PR #10 at `53a8e03`; hand the parent gitlink
      refresh to Atlas item ATLAS-INTEGRATION-027.

## HS-401 [arch] — Eunomia reduced-precision cutover (Owner: Codex)

- [x] Reconcile the preserved peer WIP and verify it compiles against Eunomia
  main before takeover.
- [x] Replace raw half types natively across scalar/ISA/tiled kernels and every
  Hermes call site; delete every direct `half` dependency from Hermes
  manifests. The lock retains transitive `half` through Eunomia and Ciborium.
- [x] Add or update value-semantic cross-backend tests for the Eunomia types.
- [x] Pass format, all-feature warning-denied Clippy, full Nextest (388/388),
  doctests, rustdoc, no-default-feature checks, dependency/source residue
  audits, and current-workspace compilation. Semver classification is
  externally blocked because the `origin/main` baseline resolves moving
  Eunomia main 0.5.0 and no longer compiles its historical raw-half calls.
  PR #8's AArch64 cross-compile and runtime NEON lanes pass, as does Miri; the
  x86 lane rerun is the remaining merge gate.
- [x] Publish and merge Hermes PR #8 at `8970ffc`, preserving the peer-owned
  kernel work and closing both CI-discovered host-sensitive regressions.
- [ ] Advance Leto to the merged Hermes/Eunomia provider state.

- [x] [patch] Converge Themis, Mnemosyne, and Eunomia onto their default
  branches and remove workspace-local patch overrides. Acceptance: the locked
  `hermes-simd` graph contains one identity for each provider; format,
  warning-denied Clippy, canonical nextest, and rustdoc are clean. Verified
  2026-07-15 with `cargo tree --locked -d -p hermes-simd`, `cargo fmt --check`,
  `cargo clippy -p hermes-simd --all-targets --all-features --locked -- -D
  warnings`, `cargo nextest run -p hermes-simd --locked --no-fail-fast`, and
  `cargo doc -p hermes-simd --no-deps --locked`. CI source policy is updated
  for the default providers and `cargo deny check` passes locally; the PR CI
  rerun remains the merge gate.

## 0.10.5 minimal runtime features

- [x] Disable inherited core defaults on the intrinsics dependency edge. Keep archive validation with the shared `alloc` and `bytecheck` dependency from [PR #335](https://github.com/ryancinsight/hermes/pull/335).
- [x] Use shared Eunomia scalar FMA and square-root routines. Keep half-even rounding and test-only standard-library access with defaults disabled.
- [x] Check the four facade configurations on Rust 1.95.0: minimal, `std` only, `mnemosyne-memory` only, and defaults. Pass strict minimal intrinsics Clippy on Apple silicon and x86-64 Linux. Pass all 487 native minimal facade and intrinsics tests.
- [x] Compile the facade for `aarch64-unknown-none` with defaults disabled using nightly `build-std=core,alloc`. Add the bare-metal check to the pinned stable CI job.
- [x] Compare an external facade consumer against main `1e1b7aee03a5e` with defaults disabled and identical Rust 1.97.0 release settings. An aligned vector allocation and SIMD sum give 3.5 in both builds. With the combined dependency lock, the graph falls from 47 to 29 packages including the fixture, and the stripped Apple-silicon executable falls from 419,584 to 319,040 bytes.
- [ ] Verify the hosted checks and repeat the external consumer check on the packaged release cohort.
