# ADR 021: Exact Processor Binding

## Status

Accepted

## Context

Hermes already owns the stack's explicit thread-affinity guards. `NumaBinding`
temporarily narrows a thread to a NUMA node while Themis owns topology discovery
and Mnemosyne owns allocation. That node-level contract cannot make a
microbenchmark reproducible on a hybrid processor: the operating system may
move one process among performance and efficiency cores inside the same node.

Apollo exposes the failure. After its benchmark profile was aligned with
release code generation, 1,024- and 2,048-point FFT comparisons became stable,
but consecutive 32,768-point runs retained separate latency bands in both
Apollo and RustFFT. More samples cannot remove a change in the processor class
executing the samples. Apollo currently has a test-only Win32
`SetThreadAffinityMask` shim; it neither restores the previous affinity nor
addresses Windows processor groups, and copying it into a benchmark would fork
the affinity contract again.

## Options

1. **Keep benchmark-local operating-system shims.** This duplicates unsafe FFI
   in every consumer, omits restoration, and makes each consumer independently
   define processor identity and processor-group behavior.
2. **Put binding in Themis.** Themis reports topology and locality; a mutable
   thread-lifetime guard is an execution mechanism, not topology data. This
   would reverse the established ownership in ADR 010.
3. **Adopt a third-party affinity crate.** Hermes already owns the narrower
   affinity role, and the required Windows processor-group and typed-error
   contract is small. A second provider would leave two stack authorities for
   the same operation.
4. **Extend Hermes' affinity module with one exact-processor guard.** Keep
   processor identity, validation, platform mutation, lifetime, restoration,
   and errors behind one public allocation-free API; consumers keep only their
   measurement policy.

## Decision

Hermes provides the thread-bound `ProcessorBinding` guard and
`ProcessorIndex`. Themis owns processor identity, affinity validation, the
operating-system calls, and readback. Hermes calls `themis::current_processor`
for placement and `themis::bind_current_thread_to` for binding and restoring.
On Linux the guard rejects processors outside the calling thread's current
affinity before asking Themis to bind. This preserves nested confinement.

The guard saves the affinity Themis reports and verifies that restoration
reads back the saved set. Windows reports the primary processor group for a
previously unbound thread that spans multiple groups. That report is what the
guard restores. `ProcessorBinding` is neither `Send` nor `Sync`; the saved
affinity belongs to the calling thread.

Binding returns a typed result that distinguishes unsupported targets, rejected
processor IDs and platform faults. The guard remains active after a failed
explicit `restore` so it can retry on drop. The API works with `no_std` and
does not allocate. The Linux restore state uses Themis's inline 4 KiB mask
to cover processor IDs through 32,767.

## Consequences

- Apollo can bind its comparison process to a named processor and delete its
  duplicated test-only Win32 shim. Processor selection remains an Apollo
  measurement-policy input; Hermes does not choose a core class.
- Exact binding allocates nothing, performs no scheduler dispatch, and adds no
  work inside a timed kernel. Construction and destruction are cold operation
  boundaries.
- Windows tests must prove exact current-processor identity, restoration of the
  reported prior group affinity, invalid-request no-mutation, and explicit
  restore behavior. Cross-target checks prove the unsupported implementation
  remains buildable; they do not prove runtime affinity on those targets.
- The public surface is additive [minor]. No compatibility alias, alternate
  guard family, or consumer-owned platform wrapper remains after adoption.

## Revision history

- 2026-12-03. Themis 0.11.6 supplies current processor and set binding in both
  feature modes. Hermes keeps the guard lifetime and typed error mapping.

- 2026-09-01: Add the Linux backend for `HS-PROCESSOR-BINDING-LINUX-2026-09-01`
  — `sched_getaffinity`/`sched_setaffinity` on the calling thread and
  `sched_getcpu`, declared directly like the Windows kernel32 calls. The
  decision is unchanged: bind returns the previous affinity for
  restore-on-drop, a processor outside the thread's allowed set is rejected
  before any mutation, and the caller verifies exactness through
  `ProcessorIndex::current`. Surfaced by apollo#252, where Linux CI benches
  ran unpinned because selection (Themis) succeeded and binding refused.
- 2026-09-01: Delegate flattened-index decomposition and native one-bit mask
  construction to Themis for `HS-THEMIS-AFFINITY-CONSUMER-2026-09-01`.
  Hermes still owns active-host validation and the thread-bound bind/restore
  mechanism, preserving the decision's topology-versus-execution boundary.
- 2026-08-31: Accepted for `HS-EXACT-PROCESSOR-BINDING-2026-08-31`, driven by
  Apollo's 32,768-point comparison variance after release-profile correction.
