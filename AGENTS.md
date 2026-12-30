# Contributor and coding-agent instructions

## Scope and layout

This is the AGE-ML core library. Scientific campaigns and paper-specific analyses
belong in the independent benchmarks repository.

- src/ageml: public package, metadata-derived version and package logger.
- src/ageml/__main__.py: main() for the console and module entry points.
- src/ageml/*/: one package per concern, listed from the inside out in docs/architecture.md. A
  package imports only those before it, and only what their __init__ exports.
- src/ageml/resources: packaged assets exposed through DIR_* and FILE_* Path constants.
- tests: offline behavioral, property and contract tests as features arrive.
- tests/data/uci: excerpts of public datasets, credited in their README.
- scripts: contributor hooks and installed-wheel checks.
- docs: architecture, provenance and the ordered reimplementation roadmap.

Read docs/next-step.md and the relevant stage of docs/reimplementation-plan.md before
implementing a new feature. Add modules when their first behavior exists.

## TDD and commits

Write a failing behavioral test, observe its intended failure, implement the smallest
complete change and refactor with tests green. Run static checks, offline tests and
affected packaging/integration checks before committing.

Use Conventional Commits and a linear merge history. Bootstrap commits use
Giovanni Ciatto <giovanni.ciatto@unibo.it>. Add no AI-assistant signatures or trailers.
The delivered initializer creates commits only after its full check sequence passes.

## Dependencies and checks

Use uv add / uv add --dev; never edit uv.lock by hand. Keep runtime integrations
optional until the behavior needing them is implemented.

Python support is initially >=3.12,<3.13. Keep requires-python, .python-version,
Ruff target and the generated CI matrix aligned. Retain strict mypy and the configured
Ruff rules. Tests must not hit the network.

Library imports must not configure logging, alter environment variables, seed global
random generators, create directories or instantiate provider clients.

Long prompts, templates and non-code assets belong in resource files. Keep names
general-to-specific, such as DIR_RESOURCES and FILE_STATE_SCHEMA.

## Scientific architecture

Templates, LLM responses and human edits produce the same data-free estimator factory.
AGE-ML owns data partitions, fitting, scoring, search, budgets and final selection.

Use structural parameter ownership and immutable source/data/protocol identities.
Infrastructure retries add attempts; source changes add revisions. Independent test
outcomes cannot drive repair or reselection. Tracking remains an observer of durable
scientific outcomes.

Introduce a small adapter boundary when an external service needs a test double or
second implementation. Do not copy the previous orchestration into the new library.
Record any selected legacy function and its source commit in docs/reuse-ledger.md.

## Generated CI and releases

Edit gha.config.yaml, then run npm ci, npx gha-gen generate and npx gha-gen check.
Commit all generated outputs. Never edit generated ci.yml by hand.

The release mapping is absent during bootstrap. The development version is
6.0.0.dev0 and pyproject.toml is the version source. Follow docs/releases.md for the
one-time first stable release; subsequent versions are automated.
