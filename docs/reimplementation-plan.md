# AGE-ML: clean reimplementation plan

**Date:** 28 December 2026  
**Scope:** design and implementation roadmap; no repository changes or implementation performed.  
**Target:** a new, maintainable AGE-ML library built from the uv template, developed through tested vertical slices.

## 1. Decision and intended result

Reimplement AGE-ML in a fresh repository with a fresh, linear history. Preserve the existing implementation as the reproducible baseline for the published work. Reuse small, tested pieces where they fit the new design; do not make the new package depend on the old application.

The defining architectural decision is:

> Templates, LLM generation and human edits produce the same kind of versioned estimator factory. AGE-ML owns data partitions, fitting, scoring, search, budgets, provenance and final selection.

This makes HPO, multiple seeds, reruns and remote execution extensions of one execution path. “Agents” can be application services with explicit inputs and outputs; an agent framework is not required as the core orchestration dependency.

### Concrete defaults

| Decision | Choice |
|---|---|
| Repository organization | A dedicated AGE-ML organization; proposed repositories are age-ml and benchmarks. Confirm the organization slug during creation. |
| Core distribution / import / CLI | age-ml / ageml / ageml |
| Layout | src/ageml, with tests and packaged resources |
| Build and environment | uv, uv_build, committed uv.lock |
| Initial supported interpreter | Python 3.12; widen only after the same compatibility suite passes on additional versions |
| Core implementation | Typed Python application services, Pydantic v2 immutable records, strict YAML loading, scikit-learn components, Z3 planning |
| Local persistence | Coordinator-owned SQLite state plus immutable filesystem artifacts |
| Source generation | Versioned Jinja templates with explicit extension points; LLM and human revisions use the same contract |
| Quality tools | pytest, Hypothesis, Ruff, strict mypy, coverage, installed-wheel integration tests |
| Optional integrations | Provider SDKs, MLflow, Optuna, fairness/privacy packages and remote executors are extras |
| Initial release line | Rebuilt 6.x, assuming the inspected 5.8.2 remains the latest existing major when implementation starts |
| Compatibility | Explicitly new API/schema; provide a documented migration map instead of carrying the old internal API forward |

Use one core distribution initially. Introduce optional adapter packages inside it before creating separately released plugins. Keep campaign orchestration, dataset downloads, baselines, analyses, plots and paper assets in the benchmarks repository.

This plan supersedes the earlier audit’s incremental-refactoring sequence. Its findings become requirements and regression fixtures for the replacement.

## 2. Establish the repository correctly

The inspected template is pinned at **f7e194d43873fdacc66efa64e3b04cd2c8f3a769**. It uses a flat package layout, generated CI and semantic-release. Its rename helper turns age-ml into age_ml, so retaining the existing public import spelling ageml requires an explicit bootstrap rename. [Template configuration][template-pyproject] · [Initializer][template-rename] · [Contributor instructions][template-agents]

Perform this sequence as S0, before product code:

1. Import the pinned template tree into a new local repository, retaining its license and attribution. Record the upstream commit in docs/provenance.md. Stage the imported files: the rename helper operates on tracked text.
2. Run the template rename helper with project name age-ml and the maintainers’ actual names/email addresses. Then explicitly establish src/ageml and the ageml CLI. Update imports, tests, entry points, task paths, resource paths and AGENTS.md together.
3. Set uv_build module-name to ageml and module-root to src. Use the existing entry-point convention: ageml.__main__:main, also callable through python -m ageml.
4. Remove the template’s demonstration application/tests, replacing them with package, CLI and resource acceptance tests. Remove the inherited CHANGELOG.md, one-shot init workflow and rename script after using the local initialization path.
5. Set the development version to 6.0.0.dev0, subject to checking the existing package release line. Set the local interpreter to 3.12, requires-python to >=3.12,<3.13, Ruff to py312 and the initial CI version list to ['3.12'].
6. Retain the template’s generated-CI mechanism. During development, omit the complete release mapping from gha.config.yaml. Configure validation on Linux, Windows and macOS; container execution gets a separate Linux integration gate.
7. Run uv lock after changing project metadata, Python support or dependencies, before using locked checks. Use the Node toolchain selected by the template’s package.json, run npm ci, regenerate CI and check its consistency. Commit the configuration, generated workflow, generated scripts and generator lock together.
8. Enable strict mypy and an explicit Ruff rule set, initially E, F, I, UP, B, SIM and RUF. Keep narrowly documented typing exceptions at untyped third-party boundaries. Keep library imports free of logging configuration, environment changes and directory creation.
9. Add a wheel build/install smoke test in a fresh environment outside the checkout, containing only the wheel and its declared runtime dependencies. Cover imports, CLI help/version and packaged resources; S1 adds a real pipeline. Keep prompts, templates, default profiles and schemas under package resources.
10. Require the generated Gate check and a linear merge policy. Install the local hooks and document the TDD procedure below.

Initial CI source configuration:

~~~yaml
schemaVersion: 1
name: CI
profile: python-uv
options:
  os: [ubuntu-latest, windows-latest, macos-latest]
  versions: ['3.12']
renovate: false
~~~

The absence of release is the generator’s supported validation-only configuration. With release enabled, stable-branch pushes trigger releases; manual: true additionally permits manual dispatch. [Generator release reference][gha-release] · [Template release configuration][template-release]

### Release bootstrap

Keep publication disabled until S10. At that milestone, verify package ownership and the next available major, prepare and publish the first real rebuilt release, and tag that released commit. Explicitly set the release tag format to v followed by the version, using v6.0.0 for the planned first release. Enable semantic-release for subsequent releases against that matching real baseline.

Fresh Git history needs this explicit first-release handoff: semantic-release derives release history from tags, and its default first version is 1.0.0. Merely putting 6.x in pyproject.toml does not establish a prior release. Document the one-time bootstrap rule in the new AGENTS.md; subsequent versions remain automated. [Version calculation][release-next] · [First-release constant][release-constant]

## 3. Architecture

### 3.1 Responsibilities and dependency direction

Add modules when their first behavior is implemented, rather than creating all the directories as empty scaffolding.

| Boundary | Responsibility |
|---|---|
| domain | Immutable records, identities, typed domains, canonical serialization, outcomes and errors |
| specification | Strict loading, schema/reference validation, column roles, profiles and declarative rule semantics |
| planning | Bounded candidate production and independent plan validation |
| compilation | Registry-backed construction, source revisions, deterministic templates and verification reports |
| evaluation | Partitions, fold definitions, metrics, aggregation, selection and final-refit policy |
| runtime | Application services, trial/attempt transitions, budgets, proposal coordination and resume |
| adapters | SQLite/filesystem persistence, workers, providers, search integrations, tracking and remote scheduling |
| api / cli | Stable user operations and presentation; both call the same application services |
| resources | Default specifications, templates, prompts and other packaged assets |

Dependencies point inward. Domain records do not import provider clients, MLflow, worker implementations or experiments. Provider/executor adapters do not implement alternative selection protocols. Introduce a port when an external boundary needs a test double or a second implementation; avoid a generic plugin framework.

Use one validated record model for public, persisted and worker-facing contracts where practical. Frozen records must contain immutable collections, not mutable dictionaries hidden behind a frozen outer object. Version serialized contracts and database migrations from their first introduction.

Expose independently callable operations for specification validation, planning, compilation, verification, execution, resume, revision import, selective rerun and finalization. Each consumes/returns the records below; the convenience run operation composes them. This gives humans and benchmark runners access to saved intermediate work without invoking planning or generation again.

### 3.2 Invariants

| Invariant | Observable consequence |
|---|---|
| One constraint semantics | Solver output is independently validated; candidate-specific rules retain candidate identity. |
| One owner per parameter | Repeated names and repeated components bind independently and remain traceable. |
| Construction is separate from learning | Source implements a factory; AGE-ML controls partitions, fit calls and scoring. |
| Test isolation | Search, generation and ranking cannot inspect independent test outcomes. |
| Immutable scientific evidence | Editing source/configuration creates new dependent identities, never overwrites an earlier result. |
| Trials differ from attempts | Infrastructure retry preserves the logical trial; repaired code creates a new revision and trial. |
| Durable completion | A result is eligible only after its artifacts and authoritative record are committed. |
| Seeds differ from execution identity | Scientific seeds never determine run, attempt or trace uniqueness. |
| Frozen finalization | Winner and refit policy are fixed before independent testing. |
| Tracking is observational | Tracker/export failure cannot erase a result, change selection or turn failure into success. |

### 3.3 Parameter and component identities

Use a structured **ParameterKey(node_id, candidate_id, name)**.

- node_id identifies a stable occurrence, including nested preprocessing components. Reordering steps does not rename their identities.
- candidate_id resolves to an exact versioned registry entry.
- name identifies the parameter within that candidate.

Thus imputer/max_iter and classifier/max_iter are different keys, as are two occurrences of the same candidate. Native names such as preprocess__numeric__imputer__max_iter are derived bindings. Never recover ownership by splitting display strings.

The registry is the shared source of component identity, parameter types/defaults/domains, native codecs, construction templates, task/data capabilities, metadata requirements and seed targets. Validate unsupported combinations before fitting.

Support finite choices and bounded integer/continuous/logarithmic domains. A codec converts a declared native tuple parameter, such as feature_range, from its serialized representation. Reject incorrect scalar types with a field-path diagnostic; do not rely on an LLM to repair YAML typing.

Represent a sequential outer ML pipeline with explicit composite preprocessing nodes, including column routing. This covers ColumnTransformer-style mixed data and later resampling without introducing a general workflow DAG engine. Every inserted imputer, encoder and selector remains part of the resolved plan.

The planner selects compatible structures; HPO instantiates their parameter domains, and every proposal is validated before execution. Planning does not materialize the parameter Cartesian product.

### 3.4 Code contract and verification

All source origins implement the same proposed contract:

~~~python
def build_pipeline(context: BuildContext) -> Estimator: ...
~~~

BuildContext contains approved schema/column roles, resolved bindings and assigned seeds. It contains no rows, target vectors, dataset paths, provider credentials or evaluation callback.

Reviewed templates construct the ordinary catalog deterministically. LLMs can fill declared extension points or produce a factory under that contract. Human edits create child revisions of the same artifact.

Each revision passes a verification report tied to **source, plan, environment, checker version and policy**:

1. Syntax, signature and bounded AST analysis.
2. Import/dependency, formatting, lint and type checks.
3. Component identity/order, parameter ownership, permitted binding mechanism and structural plan-conformance checks.
4. A controlled constructor/smoke check, then protocol-specific runtime checks.

Report pass, fail or unknown for each property. Unknown cannot satisfy a required property. Record what each check establishes; static analysis cannot prove arbitrary Python behavior.

Separate source verification from trial admission. Verify the factory once against its plan, registry and binding contract. For each concrete trial, validate its values against the typed domains and check the constructed estimator's actual bindings and seed assignments before fitting. Persist that binding check with the trial. Changing parameters within the verified contract does not require regenerating or reverifying unchanged source.

If an edit changes the intended pipeline, require an explicit revised plan. The checked source and the selected plan must not silently diverge.

The runtime imports and deserializes model artifacts inside workers. Workers return typed predictions and artifact references; the trusted scoring path validates row IDs, shape, class order and completeness before calculating metrics. The coordinator does not load arbitrary generated-model pickles.

### 3.5 Artifacts and state

The minimum contracts are:

| Record | Essential identity/content |
|---|---|
| DatasetSnapshot | Data/schema identity, stable row occurrence IDs, column roles and provenance |
| EvaluationPlan | Fixed partitions/folds, task, metric direction/prediction type, aggregation, ties and refit policy |
| PipelinePlan | Resolved ordered/composite nodes, exact registry entries, bindings and constraint evidence |
| CodeRevision | Source/hash, parent, origin and template/provider/prompt/environment provenance |
| VerificationReport | Exact revision/plan checked, checker/policy identity and property-level outcomes |
| TrialSpec | Data/split/plan/source/environment identities, concrete bindings, seed assignments and protocol |
| TrialAttempt | Trial/fold reference, unique attempt/lease, lifecycle and failure/resource observations |
| TrialResult | Complete fold outcomes, predictions, metrics, artifacts and accepted attempt |
| ConfigurationObservation | Plan/revision/parameters/protocol/environment and expected seed set, aggregate score or explicit incomplete/failed status |
| SelectionRecord | Eligible result set, objective, deterministic selection and final-refit configuration |
| FinalEvaluation | Frozen model lineage, independent-test attempt state and accepted result |

A trial fingerprint includes all inputs that can affect scientific behavior. Persist its canonical payload alongside its digest. Resource settings that can affect behavior, such as thread counts, belong in the recorded execution context.

Within that provenance, distinguish fit/prediction identity from scoring identity. Source, bindings, data, partitions and relevant execution settings determine prediction reuse; metric definitions and selection rules determine scoring/selection reuse. Changing the objective invalidates adaptive search state even when compatible predictions can be rescored.

A run has a unique execution ID; scientific fingerprints may match across runs. Reuse is explicit and checked against the protocol and artifact availability.

For local execution, the coordinator is the sole SQLite writer. Stage and verify immutable artifacts first, then commit references and state transactionally. A crash before commit can leave unreferenced bytes; a crash after commit allows recovery without repeating fitting. Keep lifecycle events in the same store rather than introducing a separate event-sourcing framework.

Each attempt owns its workspace. Cleanup and retention operate only on recorded ownership and references. No shared cwd/tmp or cwd/out paths, process-global clients or environment mutation.

MLflow consumes committed events through an optional observer. Local scientific results remain usable if tracing, cost accounting or export fails. Unavailable costs are null with a reason, not zero.

### 3.6 Evaluation and randomness

Reserve an independent test partition before profiling or candidate generation. Derive LLM-visible metadata from permitted development data. Fit learned preprocessing inside each training fold.

The coordinator derives a fixed set of fold work items from each trial. Every fold executes in a fresh worker/workspace with only its training labels and unlabeled validation features. Generated-code isolation prevents cross-fold caches, artifacts or credentials from exposing other labels. Key fold outcomes by trial, fold and attempt, recover completed evidence, and reduce the complete expected fold set in the coordinator. These are bounded children of a trial, not a second workflow engine.

Validation/CV is the selection signal. Predeclare metrics, prediction kinds, class ordering, aggregation, failure handling and tie policy. A failed fold cannot disappear from an average.

Multi-seed execution reuses the same verified source unless generation variability is the intended experiment. Separate:

- split seed;
- planning seed;
- HPO seed;
- estimator seed;
- generation seed, when supported, and generation repetition identity.

Derive estimator assignments from stable scientific coordinates, not scheduling order. Exclude conflicts between seed-controlled parameters and tuned domains. Keep privacy mechanism randomness outside ordinary public seed injection.

For repeated estimator seeds, the default selection unit is a configuration evaluated across the predeclared seed set, using its aggregate validation score. Require the expected repetitions to complete; do not choose the luckiest seed or average only successes. Declare the seed for final refitting before testing.

Freeze the winning configuration aggregate, then refit it on permitted development data according to the predeclared policy. Persist the exact final model artifact hash, source/configuration, refit data, seed and environment before granting test access. A CV fold model is not silently exported as a full-development-data model.

The final-test ledger permits **at most one automatic test attempt**. Commit “started” before granting access. Recover already committed predictions/results after a crash; if test access occurred without a durable recoverable outcome, mark finalization interrupted. Do not select another model or silently restart an uncertain test attempt.

Editing after viewing test results does not restore independence merely by creating a new run ID. A new confirmatory evaluation requires fresh heldout data or an appropriate predeclared evaluation protocol.

Metric-only rescoring of retained development predictions can support a new selection policy. Rescoring retained independent-test predictions remains attached to the original evaluation and is labeled post hoc; it does not create a fresh confirmatory result.

### 3.7 Concurrency and extension points

Use one coordinator-owned LLM broker with endpoint-specific admission control. Training workers receive no provider clients or credentials. With llm.max_inflight=1 and execution.workers=8, generation is serialized while completed factories train in parallel.

The limit covers all runs sharing that runtime. Independently launched coordinators require a shared gateway for an endpoint-wide limit; do not describe an in-process semaphore as globally effective.

Separate proposal from evaluation. Grid, random and TPE strategies propose concrete parameter assignments through one ask/tell contract. Start with per-plan search and a deterministic global budget allocator. Persist proposal and observation order; a seed alone does not reproduce arbitrary asynchronous adaptive search.

The proposer receives one completed objective per configuration only after the required folds and estimator seeds complete. Failed, interrupted and pruned groups have explicit feedback; partial or success-only averages are never submitted as completed objectives.

Declare separate bounds on planning time/plans, trials, fit calls, LLM requests and total elapsed time. One configuration × estimator seed is a trial; k-fold evaluation consumes k fits. Reserve final-refit work explicitly. Queueing, retries and repairs consume declared budgets.

Reserve admission budgets atomically before dispatching parallel work. Admit complete seed/fold groups only when their required allocation is available; preserve the final-refit reservation. Cancellation/deadline expiry prevents queued work from starting.

A remote backend receives serializable jobs with immutable artifact references, resources, deadline and idempotency/attempt identity. It replaces execution transport; scientific protocol and selection remain unchanged.

## 4. TDD and the linear development line

For every bounded behavior:

1. Write a failing acceptance/regression test describing an external contract.
2. Run it and verify that it fails for the intended missing behavior.
3. Implement the smallest complete change, using legacy code only if it fits the new boundary.
4. Refactor with the test suite green.
5. Run relevant integration checks, full offline tests and static checks.
6. Submit one green, reviewable commit/PR with the test, implementation and documentation.

Use short-lived branches and squash merges. Record the observed red failure and green verification in the PR description. Main stays green throughout: the template explicitly requires checks and tests before committing. [Contributor instructions][template-agents]

Split the stages below into small green PRs when necessary. Finish each stage’s acceptance gate before starting dependent feature work. Avoid parallel long-lived rewrites of planner, executor and evaluator against guessed interfaces.

Routine commands, after dependency changes have updated the lock through uv:

~~~bash
uv sync --locked
uv run poe test
uv run poe static-checks
uv run poe coverage
uv run poe coverage-report
uv build
~~~

For CI configuration changes:

~~~bash
npm ci
npx gha-gen generate
npx gha-gen check
~~~

Use uv add / uv add --dev for dependencies. Add a dependency only when a tested slice needs it. Keep default tests offline: deterministic providers, HTTP stubs, fake clocks and small local datasets replace live services.

## 5. Ordered implementation stages

### S0 — Bootstrap the distribution

**Deliverable:** the named, installable package and quality gates from Section 2.

**Red tests:** a built wheel imports outside the checkout with only declared runtime dependencies; CLI help/version work; a bundled resource loads; optional integrations are not imported by the core package; import does not configure logging or create files.

**Green/refactor:** adapt the template, package resources, align Python declarations and generated CI, establish strict checks. Document the first architecture decisions and TDD rule.

**Commit example:** chore: bootstrap AGE-ML from the pinned uv template

**Gate:** clean-wheel smoke test and offline checks pass on the declared platforms.

### S1 — Run one deterministic pipeline

**Deliverable:** a real offline run through the public Python API, with an explicit plan and a shipped construction template.

**Red tests:**

- A small classification dataset runs through imputation, scaling and a classifier.
- Learned steps fit only on the training partition; output labels the validation score as selection evidence.
- Test data is reserved and never supplied to the trial.
- Plan, source, parameters, splits, seeds and result are recoverable from the owned run directory.
- Identical scientific inputs retain fingerprints while separate runs get unique execution IDs.

**Green/refactor:** implement only the records needed by that path, including source revision identity, one template, trusted local execution, host scoring and minimal SQLite/artifact persistence. Keep construction data-free. Demonstrate the run from an installed wheel without development dependencies, source checkout or undeclared extras.

**Commit examples:** feat: execute an explicit template pipeline; feat: persist reproducible run artifacts

**Gate G0:** an actual working AGE-ML slice before generic planning, distributed execution or LLM infrastructure.

### S2 — Strict specifications and qualified bindings

**Deliverable:** versioned YAML input, explicit tasks/column roles and collision-safe parameter application.

**Red tests:**

- Duplicate YAML keys, unknown fields/references, duplicate node IDs, empty domains and invalid budget ranges/types fail with field paths.
- Validation never changes its input.
- Two max_iter parameters and repeated occurrences of one candidate bind independently.
- Numeric, categorical and native tuple-valued domains round-trip without silent reinterpretation.
- Task/candidate mismatch, zero estimators and multiple terminal estimators reject deterministically.

**Green/refactor:** add the strict loader, canonical records, component registry and native codecs. Introduce numeric and mixed-column classification/regression examples. Declare feature, target, group, sensitive, time and sample-weight roles; unsupported policy requests fail preflight.

The CLI run command delegates to the API established in S1. Keep schema generation, diagnostics and example documentation synchronized.

**Commit examples:** feat: validate versioned pipeline specifications; fix: preserve parameter ownership in bindings

**Gate:** all declared values have explicit owners and valid native bindings.

### S3 — Correct and bounded planning

**Deliverable:** admissible plans under an explicit, independently tested constraint semantics.

**Red tests:**

- Requiring candidate A rejects B; forbidding A still allows B where appropriate.
- Omitting optional B from A→B→C preserves A→C.
- Exactly one task-compatible estimator is selected regardless of the target column’s name.
- Tiny finite specifications produce manually enumerated expected plan sets.
- Property tests compare the production solver against an independently written finite reference interpreter.
- Deadline/plan limits stop work at the solver boundary and report truncation.

**Green/refactor:** define pure rule semantics first, then implement the Z3 translation and bounded enumeration. Validate every emitted plan independently. Provide rule IDs in unsatisfiable/invalid diagnostics.

Keep hard validity separate from soft preferences. Deterministic data predicates use development-only profiles. An unresolved semantic condition remains unknown; LLM-backed judgments arrive in S7 with their own recorded evidence.

Do not enumerate and sort an unlimited plan space merely to return K plans. Report whether sampling is complete, bounded or truncated without claiming unsupported uniformity.

**Commit examples:** feat: define candidate-aware constraint semantics; feat: enumerate valid plans within budgets

**Gate:** solver, reference oracle and plan validator agree on the finite test corpus.

### S4 — Independent trials, resume and seeds

**Deliverable:** reliable local execution across configurations and estimator seeds.

**Red tests:**

- A bad configuration does not abort subsequent valid trials.
- Exhausted execution/repair attempts remain failed after explanation/export.
- Duplicate completion is idempotent; conflicting or stale completion cannot replace a committed result.
- Crashes before and after artifact/result commit have distinct, recoverable outcomes.
- Two concurrent runs cannot overwrite/delete each other’s outputs.
- Telemetry/export failure leaves the scientific result retrievable.
- A seed sweep reuses one code revision and produces complete per-seed and aggregate results.
- Parallel dispatch cannot oversubscribe atomically reserved budgets; retries consume their allocation and cancellation prevents late starts.

**Green/refactor:** add the trial/attempt state machine, local subprocess backend, cancellation/deadlines, immutable workspaces and durable recovery. Classify invalid configuration, fitting failure, code defect, infrastructure failure, cancellation and timeout separately.

Retries create attempts; source changes create revisions with parent/origin metadata. Exercise that distinction with deterministic revision fixtures here; LLM repair arrives in S7. Persist parent/code identities with each outcome so a timed-out enclosing worker cannot make successful partial work unexportable. Aggregate status and accounting from committed outcomes rather than independent mutable counters.

**Commit examples:** feat: resume committed trials after interruption; feat: execute explicit estimator seed schedules

**Gate:** interruption and concurrent-run conformance tests pass with actual processes/files.

### S5 — CV, selection and final evaluation

**Deliverable:** a complete scientific evaluation protocol with honest model artifacts.

**Red tests:**

- Spy transformers show that no validation/test rows are fitted during search.
- Folds are identical across comparable configurations; rare-class/group/time incompatibilities fail clearly.
- Returned predictions with missing/duplicate row IDs or wrong class columns reject.
- Fold work items contain only the allowed partition inputs; fresh workers start without previous-fold state.
- Incomplete folds/seed sets cannot win through selective averaging.
- Winner, tie resolution and refit policy are durable before test access.
- The final model artifact identity is frozen before testing and cannot change during recovery.
- Refit failure prevents testing; final-test failure never selects a replacement.
- Restart after test-started recovers durable evidence or records interruption.

**Green/refactor:** port sound holdout behavior into the new records. Add CV selection, deterministic aggregation, full-development refitting and the final-test ledger. Keep model deserialization in workers and scoring in trusted code.

**Commit examples:** feat: evaluate trials with isolated cross-validation; feat: freeze and evaluate the final model

**Gate:** selection and test evidence have separate identities and access paths.

### S6 — Source verification and isolated execution

**Deliverable:** every executed source revision has an enforceable admission policy.

**Red tests:**

- Known syntax/signature/import/structure/order/binding counterexamples fail before fitting.
- Unsupported dynamic constructs return unknown or a specific policy failure.
- Editing source invalidates its verification report and all dependent trials.
- Approved template factories pass; a learned step outside the declared structure fails.
- A factory verifies once, while each parameter/seed assignment must pass a concrete binding check before fit.
- Generated workers cannot read unmounted test data, score labels, other folds' artifacts/caches or coordinator credentials.
- Worker output cannot make the coordinator deserialize a model.

**Green/refactor:** extend revision admission/verification and deterministic rendering with the static-check chain, isolated smoke checks and a local container backend. Start with supported static constructs and explicit diagnostics. Package checker resources/stubs with the wheel.

Run known reviewed templates in the local process backend; require the declared isolation backend before arbitrary LLM/human code execution. Use read-only permitted data mounts, owned scratch space, resource limits and a network policy implemented by that backend.

**Commit examples:** feat: verify source revisions against pipeline plans; feat: isolate generated pipeline execution

**Gate G1:** scientifically correct, resumable, verified deterministic AGE-ML core.

### S7 — Brokered LLM generation and semantic assistance

**Deliverable:** Ollama plus one hosted adapter, with generation independent of fitting concurrency.

**Red tests:**

- HTTP stubs cover a valid response, malformed payload, timeout, unsupported setting and bounded repair.
- Concurrent callers sharing one runtime respect max_inflight=1 while training jobs continue.
- Requests contain only approved development metadata.
- Generation, semantic judgments and repair record model/request/prompt/policy identities.
- Semantic unknown/failure cannot become a hard-valid pass.
- Cancellation and retry exhaustion preserve the correct outcome and full attempt history.

**Green/refactor:** add immutable provider configuration, injected clients, the shared broker and versioned prompts. Start with Ollama and Gemini, matching the inspected implementation’s provider scope, without inheriting its process-global environment configuration.

LLM generation fills the existing factory/template contract and always returns through S6. Semantic assistance produces structured evidence with rule IDs and uncertainty; it does not replace deterministic task/structural checks. Explanations consume committed evidence and cannot change outcome states.

**Commit examples:** feat: serialize provider requests independently of fitting; feat: generate verified pipeline revisions

**Gate:** fake/stub-provider contract suite passes offline; real-provider smoke runs are explicit external acceptance checks.

### S8 — HPO through the same trial loop

**Deliverable:** reference grid, seeded random search and an Optuna TPE adapter.

**Red tests:**

- Grid covers an exact tiny finite space.
- Random/TPE proposals respect typed and conditional domains and global budgets.
- Resume preserves observations and does not duplicate accepted trials.
- Parameter/seed trials reuse the same verified factory.
- Candidate failure is search feedback, not automatically a request to regenerate code.
- Recorded proposal/observation ordering replays correctly.
- HPO receives exactly one aggregate observation after the expected folds/seeds complete; incomplete or failed groups cannot become successful averages.
- Concurrent configuration groups respect reservations and leave final-refit capacity available.

**Green/refactor:** implement the narrow ask/tell boundary, per-plan search state and deterministic budget allocation. Use random search as the first useful alternative to grid; add TPE against the same tests. Default reproducible execution uses ordered proposal/observation batches. Record asynchronous ordering when that mode is selected.

Introduce pruning only when a component exposes a meaningful resource axis and comparable intermediate reports. CV remains an evaluation protocol, separate from the HPO strategy.

**Commit examples:** feat: search typed domains with seeded proposals; feat: add resumable TPE optimization

**Gate:** changing search strategy does not change scoring, partition or artifact semantics.

### S9 — Human edits and selective reruns

**Deliverable:** export source, register a revision, preview affected work, and rerun it.

**Red tests:**

- A human edit creates a child revision with retained provenance.
- Changing the implemented structure requires a matching revised plan.
- Code changes invalidate dependent fits/scores; unrelated completed work remains usable.
- Resume, infrastructure retry and source revision are distinct operations.
- A metric-only change can rescore compatible retained predictions without fitting.
- A new probability-based metric requires recomputation when only predicted labels were retained; changing the search objective invalidates proposer state.
- Missing retained artifacts produce a specific recomputation requirement rather than false cache success.

**Green/refactor:** derive invalidation from the existing immutable references. Implement explicit revision import and rerun selection through the existing scheduler. Show the planned work and budget before execution. Preserve previous selections/reports; distinguish development rescoring from post-hoc analysis of the original independent test.

**Commit examples:** feat: register editable pipeline revisions; feat: rerun affected trials from immutable dependencies

**Gate:** there is one trial store, one scheduler and one provenance chain for original and edited code.

### S10 — Finish the supported classical product

**Deliverable:** a complete declared default profile, documented public API and first stable rebuilt release.

**Red tests:**

- Every shipped candidate constructs, binds, fits and predicts on suitable tiny fixtures.
- All advertised parameter domains/codecs and capability constraints are exercised.
- Mixed numeric/categorical data, missing values, unseen categories and non-final target columns work.
- Installed-wheel examples run offline with their packaged YAML/templates.
- A wheel-only environment runs the core example without development dependencies or undeclared extras; each advertised extra passes its own isolated contract checks and has a clear missing-extra diagnostic.
- The tracking observer can fail without changing outcomes.
- A separate benchmark consumer reproduces its small frozen campaign from a pinned library artifact.

**Green/refactor:** complete classification/regression profiles around a tested catalog: numeric imputation/scaling, categorical imputation/encoding, explicit routing and a small set of linear, tree/ensemble and kernel models. Include conditional constraints; reject unsupported compositions.

Publish the API/schema reference, protocol semantics, seed/revision examples, Ollama configuration and migration guide. Add the optional MLflow projection here without changing the state authority. Keep data downloads, baseline packages, plotting and campaign scripts out of the core dependency set.

Run a version-pinned bridge campaign in the benchmarks repository. Compare retained behavior under identical protocols, identify intentional changes and explain discrepancies with the published baseline. Do not require agreement with known-buggy old outcomes.

**Commit examples:** feat: complete tested classical profiles; docs: publish AGE-ML contracts and migration guide

**Gate G2:** stable rebuilt AGE-ML, with the first real 6.x release and subsequent automated releases enabled.

## 6. Subsequent extensions, on the same development line

All four extend the existing records, scheduler and verification path. Complete one release gate at a time.

### E1 — Fairness-aware profile

Implement one complete tabular classification use case before expanding the catalog.

- Add explicit sensitive/group metadata routing through splitting, fitting and scoring; maintain row alignment through transformations.
- Integrate one established mitigation, with explicit prediction and inference-metadata capabilities.
- Declare fairness metric definitions, thresholds, missing-group behavior and selection feasibility independently of predictive ranking.
- Treat measured validation constraints as empirical checks; record subgroup sample sizes and uncertainty.
- Reject unsupported resampling/metadata combinations until their row-mapping policy is implemented.

**TDD gate:** valid and infeasible cases, missing subgroups, group-aware splits, weights and row-changing transformations are covered. The same trial protocol evaluates both constrained and unconstrained pipelines.

### E2 — One remote execution backend

Use the local container job contract for one scheduler. Default to Nomad batch jobs for a greenfield cluster; use an existing Swarm deployment if that is the actual infrastructure. Proxmox supplies hosts/VMs on which workers or the scheduler run; it is not a parallel ML API to embed throughout the library.

Add artifact transport/cache, explicit image/environment identities, leases, heartbeats, cancellation and idempotent result submission. Keep SQLite private to the coordinator; workers communicate through the coordinator protocol and never share its database on a network filesystem.

**TDD gate:** run the executor conformance suite with worker loss, coordinator restart, duplicate/late delivery, resource exhaustion and artifact-integrity failures. Run a small multi-node campaign before adding another scheduler adapter.

### E3 — Narrow privacy-aware profile

First deliver a local-data/no-egress mode: provider disclosure policy, approved metadata and execution network controls. Treat this as data locality, not a differential-privacy claim.

Then implement one bounded tabular DP workflow using an established library/accountant:

- State neighboring relation, public bounds/categories, supported preprocessing and released outputs.
- Account for every relevant fit, tuning/selection operation and release, including metadata/metrics exposed outside the boundary.
- Reserve privacy budget before work; reconcile conservatively after uncertain execution outcomes.
- Keep mechanism randomness separate from public reproducibility seeds.
- Reject unsupported compositions and exhausted budgets before starting additional work.

**TDD gate:** accounting/composition cases, concurrent reservations, interrupted work, incompatible preprocessing and forbidden releases are exercised. Release only the supported workflow with its precise privacy scope.

### E4 — LLM-informed prioritization

Add a PlanPrioritizer over already admissible plans. It receives approved development summaries and returns ranked plan IDs with structured reasons and uncertainty.

Keep an explicit exploration allocation; invalid suggestions fall back to the seeded scheduling baseline. Ranking cannot alter hard constraints, eligibility, metrics or test access.

**TDD gate:** rankings are validated and replayable, unknown IDs reject, partial/adversarial responses cannot bypass feasibility. A fixed benchmark compares quality at equal fit/time/LLM budgets against seeded non-LLM scheduling.

## 7. Selective reuse policy

Write the new contract test before importing implementation. Copy a small function into its final boundary, retain attribution and record its source commit in docs/reuse-ledger.md. A literal Git cherry-pick is suitable only when the commit is already self-contained under the new dependencies.

| Existing source | Candidate for reuse | Replacement boundary |
|---|---|---|
| [protocol.py][old-protocol] and [holdout tests][old-holdout-tests] | Split/provenance checks, validation selection, frozen winner and no test-driven fallback behavior | evaluation |
| [fitting.py][old-fitting] | Per-fold construction/clone/fit behavior and tested nested seed traversal | evaluation / worker adapter |
| [Results static checker][old-static] and its fixtures | Bounded AST interpretation and useful compliance counterexamples | compilation |
| [LLM configuration][old-llm] | Provider configuration semantics and stub cases | provider adapters |
| [storage.py][old-storage] | Owned temporary artifacts, integrity/ownership checks and retention behavior | persistence adapters |
| Existing YAML and specification tests | Intent, examples and counterexamples after correcting known defects | specification / planning tests |
| Campaign/analysis code | Dataset fixtures, baseline adapters and useful analysis functions | benchmarks only |

Reimplement the old agent state machine, app orchestration, parser/solver coupling, flat parameter transport, global RNG/client/environment handling, shared cleanup paths and tracker-dependent control flow.

Do not copy an old directory and progressively wrap away its dependencies. The measure of reuse is useful behavior preserved inside the new design, not lines retained.

## 8. Required regression and quality gates

The audit’s most important findings become acceptance cases, linked to the stages that prevent recurrence.

| Regression | Stage |
|---|---|
| Two components share max_iter without overwrite; repeated candidate instances remain distinct | S2 |
| require/forbid targets the specified candidate, not its entire stage | S3 |
| Empty/invalid plans reject and validation does not mutate input | S2–S3 |
| Requested plan count does not hide unlimited enumeration | S3 |
| Bad configurations do not abort the remaining search | S4/S8 |
| Exhausted attempts remain failed after explanation | S4/S7 |
| Scientific seeding cannot collide run/trace identities | S4 |
| Concurrent runs and resume never delete unrelated evidence | S4 |
| Successful journaled work remains exportable after worker interruption | S4 |
| Unavailable telemetry does not crash completion | S4/S10 |
| Test results never drive repair, reselection or a new candidate | S5 |
| Checked source, executed source and reported plan match | S6/S9 |
| Schema/runner/environment changes cannot silently reuse incompatible results | S4/S9/S10 |

Use unit/property tests for pure rules, contract tests for adapters, and small actual-process/container tests for lifecycle and isolation. Include fixtures with duplicate rows, target in a non-final column, missing values, rare classes, mixed types and incomplete predictions.

Measure branch coverage and inspect gaps in invariants and failure transitions. Use targeted mutation tests for parameter ownership, constraints, state transitions and partition rules. Do not substitute a coverage percentage for behavioral acceptance.

Keep live LLM campaigns, comparative ML performance and large dataset tests in the benchmark repository. Regular core CI remains deterministic and offline; integration environments exercise actual local/container/backend behavior separately.

## 9. Effort and delivery checkpoints

These are initial implementation-effort estimates for one experienced full-time maintainer with focused review, not measured implementation costs. Treat the first two gates as calibration points and update the remaining estimates from actual throughput.

| Checkpoint | Scope | Approximate effort |
|---|---|---:|
| G0 | S0–S1: package plus runnable deterministic pipeline | 1–2 person-weeks |
| G1 | S2–S6: specifications, planning, recovery, evaluation, verification/isolation | 5–8 additional person-weeks |
| G2 | S7–S10: providers, HPO, human revisions, profiles, docs and release | 4–7 additional person-weeks |
| E1 | One fairness workflow | 2–3 person-weeks |
| E2 | One remote scheduler and multi-node validation | 2–4 person-weeks |
| E3 | Locality mode plus one carefully scoped DP workflow | 3–6 person-weeks |
| E4 | Ranking implementation and controlled benchmark | 2–4 person-weeks, plus campaign runtime |

**Core implementation: approximately 10–17 person-weeks; plan 13–23 person-weeks for delivery with a roughly 30% integration/review reserve.** The extension line adds roughly 9–17 implementation person-weeks, with separate allowances for multi-node acceptance and privacy-accounting review. Privacy and cluster integration carry the most uncertainty. Real benchmark duration and infrastructure procurement are separate.

The development order is:

**S0 → S1 → S2 → S3 → S4 → S5 → S6 → S7 → S8 → S9 → S10 → E1 → E2 → E3 → E4.**

Organization administration, archival preparation and review can proceed alongside it. Product implementation follows one dependency-ordered main line.

## 10. Definition of completion

The rebuild is ready for its core stable release when:

- A clean wheel runs the documented classical examples without an LLM or tracker.
- All source origins use the same plan, revision, verification, trial and evaluation contracts.
- Every advertised spec field/candidate is validated, implemented, tested and documented.
- Seed sweeps, resume and source revision preserve precise provenance and correct evaluation boundaries.
- An Ollama endpoint can operate at one admitted request while fitting proceeds independently.
- Grid, random and TPE strategies share one evaluation path.
- Interrupted/failed runs retain truthful states and recoverable evidence.
- The benchmark repository consumes an exact distribution/environment and accounts for differences from the published baseline.
- The core package contains no campaign or paper machinery, and optional adapters remain optional.
- Main has a linear, green history and releases use the verified generated-CI process.

## Evidence and source pins

This is a proposed design. Repository/template statements are based on the inspected snapshots; effort and architecture choices are recommendations.

- Template: f7e194d43873fdacc66efa64e3b04cd2c8f3a769.
- Existing AGE-ML main: b187a6647c5365db3ae1365aee5094601a41d05a, package metadata 5.8.2.
- Existing results branch: 395b541b90ca902bc1d149c9aef58537596b55ac.
- Supplied paper repository: 3f55b3c287b79b3cf3bc348741beed60adbac9d4.
- Detailed audit: age-ml-preliminary-audit-and-roadmap-2026-12-28.md (retained separately in the project; the implementation requirements are included in this plan).
- Existing issue references: [parameter collisions #258](https://github.com/Mala1180/age-ml/issues/258), [seed/trace behavior #259](https://github.com/Mala1180/age-ml/issues/259).

[template-pyproject]: https://github.com/pslab-foundry/template-python-project-uv/blob/f7e194d43873fdacc66efa64e3b04cd2c8f3a769/pyproject.toml
[template-rename]: https://github.com/pslab-foundry/template-python-project-uv/blob/f7e194d43873fdacc66efa64e3b04cd2c8f3a769/rename-template.sh
[template-agents]: https://github.com/pslab-foundry/template-python-project-uv/blob/f7e194d43873fdacc66efa64e3b04cd2c8f3a769/AGENTS.md
[template-release]: https://github.com/pslab-foundry/template-python-project-uv/blob/f7e194d43873fdacc66efa64e3b04cd2c8f3a769/release.config.mjs
[gha-release]: https://github.com/pslab-foundry/gha-gen/blob/b1aaf7a3c4163f3675657f0117e02396b5658cbe/docs/configuration.md#release
[release-next]: https://github.com/semantic-release/core/blob/25d6c168ae43b25dba630642e2d4fe512f50c0ec/lib/get-next-version.js
[release-constant]: https://github.com/semantic-release/core/blob/25d6c168ae43b25dba630642e2d4fe512f50c0ec/lib/definitions/constants.js
[old-protocol]: https://github.com/Mala1180/age-ml/blob/b187a6647c5365db3ae1365aee5094601a41d05a/ageml/protocol.py
[old-holdout-tests]: https://github.com/Mala1180/age-ml/blob/b187a6647c5365db3ae1365aee5094601a41d05a/tests/protocol/test_holdout.py
[old-fitting]: https://github.com/Mala1180/age-ml/blob/b187a6647c5365db3ae1365aee5094601a41d05a/ageml/fitting.py
[old-static]: https://github.com/Mala1180/age-ml/blob/395b541b90ca902bc1d149c9aef58537596b55ac/scripts/_compliance_static.py
[old-llm]: https://github.com/Mala1180/age-ml/blob/b187a6647c5365db3ae1365aee5094601a41d05a/ageml/common/llm_config.py
[old-storage]: https://github.com/Mala1180/age-ml/blob/b187a6647c5365db3ae1365aee5094601a41d05a/ageml/storage.py

