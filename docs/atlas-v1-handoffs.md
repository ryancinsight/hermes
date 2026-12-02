# hermes Atlas v1 release handoffs

Atlas audited [`5f4f3cd3`](https://github.com/ryancinsight/hermes/commit/5f4f3cd3c6c29eef8b0777c4da12dfece09661e3) on 2026-12-02. Default [`89730387`](https://github.com/ryancinsight/hermes/commit/897303871b17a22c52560749b13dddffdaa65df0) is a separate candidate (Merge pull request #321 from ryancinsight/docs/hermes-spmv-panics-doc). Compare its manifest changes before moving Atlas. Start with **0.10.x → v1 prereleases** and choose exact package candidate numbers through the local release plan.

[Atlas provider and consumer contracts](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/README.md#provider-changes-and-consumer-acceptance) · [Atlas patch sprint checklist](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md) · [Full crate dependency inventory](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/dependencies.tsv)

## Dependency backlog

- Incoming gates **F01, F03, F13**. Inspect the actual dependency version, source and activated feature before changing a product path.
- Outgoing gates **F03**. Replay Leto CSR, Apollo transforms and Coeus CPU with ISA and fallback differential tests, and preserve timestamp semantics for the selected Horae line.

## Release checklist

- [ ] Select the next local patch or an existing artifact for evidence-only work. Record the source, resolved crate graph and acceptance target for scaled CSR and SIMD scalar/fallback behavior.
- [ ] Close the required incoming gates for the selected crate and run the normal product path. Record native target/device, independent oracle and clean consumer evidence where required.
- [ ] Close the named outgoing handoffs. Record the reviewed artifact or Git revision, consumer lock, enabled feature and acceptance output. Repeat when a dependency or support claim changes.
- [ ] Close the next local minor gate with the compatible provider adoption and publish rehearsal where applicable. Record an individual row for each additional patch sprint and use the local release ledger for the package version.
- [ ] At beta freeze the supported crate, file, binding or application contracts. At RC rerun required consumer and platform paths against the exact release artifacts. Promote the stable line when its local and Atlas handoff exits pass.

## Atlas sprint checkpoints

Use these integration sprint numbers when recording cross-repo evidence. Add the actual local package version, exact revision and target in the same record. The member’s release ladder determines which local patch or minor carries each change.

| Atlas sprint | Deliverable or consumer proof |
| --- | --- |
| [v0.1.2](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v01x--establish-the-scope-exact-baseline-and-owners) | Check Atlas pin vs local release branch and record any source or manifest drift. |
| [v0.2.1](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v02x--freeze-the-first-provider-contracts) | Qualify Eunomia subnormal integer powers and scalar layout at the Rust floor (F01). |
| [v0.2.3](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v02x--freeze-the-first-provider-contracts) | Prove Themis topology fallback, affinity and deterministic failure behavior (F03). |
| [v0.2.4](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v02x--freeze-the-first-provider-contracts) | Prove Melinoe branded disjoint partitions and the declared atomic target floor (F03). |
| [v0.2.5](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v02x--freeze-the-first-provider-contracts) | Prove Mnemosyne alignment, ownership, reclamation and failure rollback under its real callers (F03). |
| [v0.2.6](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v02x--freeze-the-first-provider-contracts) | Qualify Hermes scaled CSR ISA dispatch with independent CPU reference and fallback (F03). |
| [v0.3.5](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v03x--qualify-numerical-and-scientific-provider-increments) | Prove Horae rejection, convergence order and civil/elapsed time boundaries (F13). |
| [v0.7.1](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v07x--qualify-cross-product-interoperability-and-distribution) | Dry-run the exact publishable package closure or rebuild the declared Git source from an external checkout. |
| [v0.9.3](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v09x--prepare-stable-candidates-and-the-graph-freeze) | Compare the supported public API and file compatibility against the local release baseline. |
| [v0.9.4](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v09x--prepare-stable-candidates-and-the-graph-freeze) | Install the declared artifacts independently and retain consumer feature, version and source evidence. |

## Crates at the audited pin

| Package | Version | Publication setting | Local required dependencies |
| --- | --- | --- | --- |
| [`hermes-simd`](https://github.com/ryancinsight/hermes/blob/5f4f3cd3c6c29eef8b0777c4da12dfece09661e3/crates/hermes-simd/Cargo.toml) | 0.10.0 | publish permitted by manifest | `hermes-simd-core`, `hermes-simd-intrinsics`, `hermes-simd-macros`, `hermes-simd-types` |
| [`hermes-simd-benches`](https://github.com/ryancinsight/hermes/blob/5f4f3cd3c6c29eef8b0777c4da12dfece09661e3/crates/hermes-simd-benches/Cargo.toml) | 0.10.0 | publish=false | `hermes-simd`, `hermes-simd-core` |
| [`hermes-simd-core`](https://github.com/ryancinsight/hermes/blob/5f4f3cd3c6c29eef8b0777c4da12dfece09661e3/crates/hermes-simd-core/Cargo.toml) | 0.10.0 | publish permitted by manifest | — |
| [`hermes-simd-examples`](https://github.com/ryancinsight/hermes/blob/5f4f3cd3c6c29eef8b0777c4da12dfece09661e3/crates/hermes-simd-examples/Cargo.toml) | 0.10.0 | publish=false | `hermes-simd` |
| [`hermes-simd-intrinsics`](https://github.com/ryancinsight/hermes/blob/5f4f3cd3c6c29eef8b0777c4da12dfece09661e3/crates/hermes-simd-intrinsics/Cargo.toml) | 0.10.0 | publish permitted by manifest | `hermes-simd-core`, `hermes-simd-macros` |
| [`hermes-simd-macros`](https://github.com/ryancinsight/hermes/blob/5f4f3cd3c6c29eef8b0777c4da12dfece09661e3/crates/hermes-simd-macros/Cargo.toml) | 0.9.0 | publish permitted by manifest | — |
| [`hermes-simd-types`](https://github.com/ryancinsight/hermes/blob/5f4f3cd3c6c29eef8b0777c4da12dfece09661e3/crates/hermes-simd-types/Cargo.toml) | 0.10.0 | publish permitted by manifest | `hermes-simd-core`, `hermes-simd-intrinsics` |
