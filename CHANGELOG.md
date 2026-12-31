# Changelog

All notable changes to `pisama-detectors` are documented here.

## [Unreleased]

## [0.4.0] - 2026-12-31

### Added

- The `pisama` package (0.10.0 and later) uses this package's `injection` and
  `persona_drift` checks when both are installed. `injection` keeps what the built-in
  check finds, adds this package's findings, and also reads what tools and searches
  returned.

### Changed

- `detect_injection` goes by the words of an attack. Phrases that people also write
  every day ("act as a", "from now on you", "developer mode") no longer count by
  themselves, and a jailbreak is recognised when it says in several ways that the
  assistant has no limits. Without the text model it now flags 0 of 1,500 ordinary requests
  instead of 28, and 44 of 463 attacks from a password game (Tensor Trust) instead of 85.

### Fixed

- Injection: long texts of blank lines or one repeated character no longer take minutes.
- `[semantic]`: the specification, context, coordination and withholding checks
  use the text model. They passed it an argument it did not accept, and fell back
  to comparing words without saying so. With the model in use, their
  findings can change either way.
- Specification: a single word on its own line, as in pasted code, no longer counts
  as a requirement that a "not" elsewhere contradicts.

## [0.3.8] - 2026-10-27

### Fixed

- Reword the README's TRAIL evidence paragraph. "11 detector categories" read as a
  claim that the package has 11 detectors; the registry has 41 failure detectors
  and one cost utility. It now says "11 scoring categories". No code or evidence
  changed.

## [0.3.7] - 2026-10-27

### Changed

- Replace the bundled TRAIL evidence (`benchmarks/trail.json`, run `dfad8a45`) with
  the 2026-07-29 platform run `30efb591`. The old archive scored only annotated
  spans, so it recorded zero false positives by construction and its F1 restated
  recall. The new run scores every span: 16,609 false positives against 348 true
  positives across 11 detector categories, macro-F1 0.107, micro-F1 0.039. It is
  still in-distribution and still not an evaluation of this package release.
  `benchmarks/verify_report.py` now rejects a report with no countable false
  positives.
- Port validated backend detector fixes into 34 canonical detector files, with a
  new shared `precision_guards` module (#24). n8n schema, error, resource, timeout
  and cycle detectors and the Dify variable-leak detector change behavior; see
  the pull request for each change and its evidence.
- Persona drift degrades instead of crashing when the embedding extra is absent
  (#25).

## [0.3.6] - 2026-09-08

- Correct the package count to 41 failure detectors plus one cost utility.
- Mark historical readiness tables and registry tiers as non-certifying;
  expose an explicit `uncertified` certification status for every registry entry.
  Detector functions, thresholds and archived benchmark data are unchanged.
- Replace the retired documentation link with the canonical package guide.
- Gate publication on exact wheel and source-distribution installation checks
  across Python 3.10 through 3.13, and update the pinned PyPI publisher to 1.14.2.
- Restrict source-distribution contents to source, tests, evidence and package
  documentation; prevent generated coverage and other local output from shipping.

## [0.3.4] - 2026-07-29

### Fixed

- Correct the README license badge, which read `License: BSL 1.1`. That is not a
  valid SPDX identifier, and the nearest match a scanner lands on is `BSL-1.0`, the
  unrelated permissive Boost Software License. The badge now reads `BUSL 1.1`,
  matching the `License-Expression: BUSL-1.1` already carried in package metadata.
  The README is the PyPI long description, so the wrong badge was rendering on the
  public project page. The prose reference to "BSL-licensed" detector families is
  corrected the same way. The LICENSE file itself is unchanged and was always
  correct.

### Added

- `CODE_OF_CONDUCT.md`, the Contributor Covenant 2.1 text already used across the
  sibling Pisama repositories, reported to conduct@pisama.ai.

## [0.3.3] - 2026-07-29

### Fixed

- Declare the license as `BUSL-1.1`, the real SPDX identifier for the Business
  Source License 1.1. The previous `BSL-1.1` is not a valid SPDX identifier at all,
  and the nearest match a scanner lands on is `BSL-1.0`, the permissive Boost
  Software License. Package metadata now carries a machine-readable
  `License-Expression: BUSL-1.1`. The LICENSE file itself is unchanged.
- Repoint the TRAIL citation at the arXiv paper and the HuggingFace dataset. The
  previously cited `github.com/PatronusAI/trail` is a 404.
- Make the README's evidence links absolute. They were relative, so on the
  PyPI-rendered page they resolved to the project page rather than to
  `benchmarks/evidence.json` and `benchmarks/README.md`.
- Remove the per-category precision column from the README's TRAIL table. The
  archive records `fp = 0` in 14 of 14 categories because it scored only annotated
  errors, so precision was 1.000 by construction rather than by measurement and F1
  reduced to `2R/(1+R)`. The table is regenerated from `benchmarks/trail.json` and
  now reports F1, recall and support, with the constraint stated inline.

## [0.3.2] - 2026-07-26

### Added

- Accept structured grounding sources with citation labels in
  `detect_hallucination`.
- Accept provider-reported token counts in `detect_overflow` for callers that
  cannot rely on an offline estimate.
- Exercise statement and branch coverage in CI, including a pinned real-MiniLM
  semantic regression job.

### Changed

- Route `run_all_detectors` to the selected LangGraph, Dify, n8n, or OpenClaw
  adapters when framework metadata is present.
- Pin the optional MiniLM model to an immutable reviewed revision and download
  only its required safe artifacts.
- Count long or special-token text with bounded offline tokenization.
- Require `anthropic>=0.41.0` in the `full` extra so the documented
  `messages.count_tokens` API is available.

### Fixed

- Honor public loop window and similarity options across pairwise and
  clustering paths, validate invalid detector settings, and report correct
  loop origins.
- Count separately supplied output during overflow detection and recognize
  Claude Sonnet 4.6 pricing and context limits.
- Ground claims against matched source clauses, reject unsupported related
  claims, and validate every numbered or named citation.
- Detect direct polarity, numeric, language, and audience-scope conflicts
  without cross-pairing unrelated requirements.

## [0.3.1] - 2026-07-26

### Changed

- Measure coverage across every Python module shipped in the wheel, including
  the frozen turn-aware compatibility namespace.
- Resolve public return annotations at runtime and make the strict type
  contract analyze imported result types.
- Add failure and healthy-path contracts for the complete supported detector
  surface and compatibility checks for every turn-aware failure mode.
- Ship a PEP 561 marker and type-check the supported top-level API in CI.
- Document the legacy turn-aware namespace as frozen and outside the supported
  top-level API.
- Add CodeQL, dependency review, Dependabot, and a coverage regression gate.
- Update pinned CI and trusted-publishing actions.
- Require release tags to match both the package version and the current `main`
  commit before trusted publishing.
- Audit the resolved core dependencies and exercise the documented minimum core
  dependency versions in CI.
- Add positive public-contract tests for every Dify and OpenClaw detector.
- Correct the public cost result and decomposition input type annotations.

### Fixed

- Preserve every item in mixed-marker decomposition lists.
- Allow the benchmark verifier to validate renamed copies by their reviewed
  SHA-256 digest instead of requiring a specific filename.
- Coerce tenant threshold overrides to their declared numeric types.
- Fix all Dify and OpenClaw public functions so they invoke their real
  workflow and session analyzers instead of returning the empty metadata path.

## [0.3.0] - 2026-07-23

### Changed

- Moved embedding and clustering dependencies to the optional `semantic`
  extra, reducing the default installation footprint.
- Deferred scikit-learn loading until semantic clustering is actually needed.
- Reported the installed package version from distribution metadata.
- Added Python 3.13 and complete project URL metadata.

### Fixed

- Replaced the stale CI wheel-content assertion with installed public API and
  documented quickstart checks.
