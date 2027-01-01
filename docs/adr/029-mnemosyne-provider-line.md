# 029 — Keep Hermes on a single Mnemosyne 0.17 provider line

## Status

Accepted

## Context

[ADR 023](023-first-party-memory-source-identity.md) requires one first-party
memory provider identity. On 3e758f17 the workspace selects Mnemosyne Memory
0.17. The published Core 0.13.2 selects 0.16. Cargo considers the two
requirements disjoint. A consumer can install both, leaving the observer
and allocator with distinct hook state even when public Rust signatures
pass SemVer checks. The [release planner](https://github.com/ryancinsight/hermes/actions/runs/53123738875)
rejected Core 0.13.3 before publication.

## Decision

Require Mnemosyne Memory 0.17.1 or a later 0.17 patch.
Move Core, Intrinsics, Types and the facade to 0.14.0 together. Require
Core 0.14 from Intrinsics and Types, and Intrinsics 0.14 from Types.
Require all three from the facade. Align the unpublished examples and
benchmark requirements. Keep Macros on 0.9.0. Keep provider selection in
the workspace and preserve the existing feature switches.

## Alternatives and failure modes

Changing only Core and the facade leaves Intrinsics and Types requiring
Core ^0.13. Cargo rejects the local path graph. A bridge or a second global
allocator would leave hook state split. Reverting the provider change
would lose the packed-panel observation fixed in #426.

## Verification and migration

The pinned Atlas planner at 616a1189 reproduces the main failure. In an
isolated manifest rehearsal it selects exactly the four 0.14.0 packages.
Cargo must publish Core before Intrinsics, then Types, then the facade.
Verify the public API against each published predecessor, package the
cohort together, run default and minimal tests and observe balanced
allocation and release through the public packed-panel path.

Consumers using multiple Hermes packages must update their constraints
together, regenerate locks and inspect normal dependencies for duplicate
provider identities. Verify archive checksums, tags and the registry-only
consumer after publication. Track adoption under #429 and #405.
