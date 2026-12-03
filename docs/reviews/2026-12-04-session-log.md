# Session log - 2026-12-04

## Scope

Published the OCR-only extraction API for editor integration, gated ASR behind its default feature, and refactored the progress API to accept an `OcrTrackRequest`. Updated the workspace to version `0.8.0` and synchronized README/changelog documentation.

## Verification

| Command | Result |
|---|---|
| `cargo test -p core-perception -j 1` | Passed: 14/14 with default ASR features, including after the request-struct refactor. |
| `cargo test -p core-perception --no-default-features` | Passed: 7/7 in the previous verification for this OCR-only integration. |
| `cargo clippy -p core-perception --all-targets -j 1 -- -D warnings` | Blocked by existing `clippy::type_complexity` in unchanged `core-types`. Re-running with `-A clippy::type_complexity` passed for the changed crate and its targets. |
| `rustfmt --check --edition 2024 crates/core-perception/src/ocr/mod.rs` | Passed. |
| `cargo fmt --all -- --check` | Reports existing formatting differences in unchanged `core-qa` and `core-types`. |
| `cargo audit` | Last run reports 6 advisories, including `zip 2.6.1` and `lru 0.12.5`, plus unmaintained dependencies; audit is not clean. |
| `graphify update .` | Completed; graph artifacts remain ignored by Git. |

No full Vision Studio workspace test or end-to-end OCR video/model run was performed in this session.
