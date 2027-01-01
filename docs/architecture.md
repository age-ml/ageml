# Architecture decisions

The complete contracts and stage acceptance tests are in
[reimplementation-plan.md](reimplementation-plan.md).

## One scientific execution path

Templates, LLM responses and human edits create versions of a data-free estimator
factory. AGE-ML owns partitions, fitting, prediction validation, scoring, search,
selection and final testing.

Parameter identity is the structured triple of stable node occurrence, versioned
candidate and parameter name. Native estimator paths are derived bindings.

A logical trial evaluates one configuration and estimator seed under a fixed
evaluation plan. Fold work items run in fresh workers. The coordinator requires all
expected outcomes and aggregates across the declared seed set before informing HPO.

Infrastructure retries add attempts. Source edits add revisions and invalidate
dependent work. Independent testing follows a frozen winner and exact refitted model.

## Boundaries

| Package | Owns |
|---|---|
| `domain`, `defaults`, `resources` | Immutable records and identities; default values; packaged files |
| `factory`, `estimators` | What pipeline source imports from AGE-ML, so their names stay fixed |
| `components` | Versioned components, their typed parameters, metrics, and the registry of tasks |
| `llm` | Requests, prompts, providers and the broker |
| `specification` | Binding a specification to a dataset by declaration and inspection, records, settings, strict loading, located defects, and the pipeline as a tree of which only the applicable part is planned |
| `assistance` | What a model says before planning: columns, orders, values to try and rules, and the facts it may see |
| `pipelines` | Plans as code: compilation, verification and generation by a model |
| `planning` | Rule semantics, preferences, the solver and the planner |
| `search` | Which plan and values to try next |
| `evaluation` | Partitions, trusted scoring and aggregation |
| `execution` | Jobs, the worker, and local, container or Nomad backends |
| `runs` | The store, coordinator, finalization, reports, repeats and revisions |
| `tracking`, `api`, `cli` | The MLflow view, user operations and the command line |

Each may import only those above it, and enters another package through what its `__init__`
exports; `tests/test_architecture.py` checks both. Inside `runs`, `session` holds what one
execution works with, `lifecycle` creates and continues runs, and the coordinator and finalizer do
the work. `import ageml` stays free of scientific dependencies; users import `ageml.api`.

Each run owns one directory: `state.sqlite` holds the authoritative records and
`artifacts/` the content-addressed files they reference, staged before the commit.

The coordinator owns local SQLite state and immutable artifact references. Tracking
is an observer. The benchmark repository consumes distributions through the public
API and owns campaigns, datasets, baselines and paper-specific analyses.

`tracking` projects finished evidence to MLflow. It depends on the reports, nothing depends on
it, and it keeps no state of its own: tags on the MLflow side say what was already sent.

## Source verification

`pipelines.verification` reads factory source without executing it, walking the returned expression
beside its plan. It reports syntax, signature, imports, structure and bindings as pass, fail
or unknown, and all five must pass before a configuration is admitted. Only literal
compositions of registry components are readable; anything else is unknown. The source is
verified once per plan. Each trial then has its values and seeds read back from the
constructed estimator before fitting, and a result is accepted only if they match.

This is an admission check, not a sandbox: `LocalBackend` runs reviewed templates only.

Source written by a model is the template with its step expressions replaced, so a model can
vary neither the structure nor the surrounding code.

`cli.settings` gives each setting one path, from which its option and environment variable follow.
Only the command line reads the environment; `load_specification` receives the result as
overrides, so a run records the effective values and does not depend on where they came from.

## Isolated execution

`ContainerBackend(image)` runs each job in a fresh Podman container for source nobody has
reviewed. The staged inputs are mounted read-only. The only writable paths are a small
in-memory `/tmp` and existing files mounted for the outputs of that mode, so a worker cannot
add files or plant links for the coordinator to follow. There is no network, capability, root
user or inherited credential, and memory, CPU, processes, file size and console output are
bounded. Podman itself ends a container whose coordinator died.

Images are resolved to their identity up front and never pulled during a run. The identity
belongs to the run's environment, so a run cannot be resumed in another image or outside one.
Build the image with `uv run poe worker-image`, again after changing the library or its lock,
and check the real isolation with `uv run poe container-test`. Those tests are separate from
the offline suite. A worker can still report invented predictions; what it cannot obtain is
the labels they are scored against.

## Remote execution

`NomadBackend` keeps one batch job of identical containers and sends each staged workspace to one of
them through `alloc exec`, whose standard streams carry a line of JSON and then files. A command
serves one fit after another, because Nomad loses about 1% of commands as they start. There,
`execution.remote` keeps files by digest, runs the same worker through `LocalBackend` and returns the
outcome. The coordinator still owns the store: a container knows neither the run nor the cluster.
The library travels inside the job specification, since the version in use may not be published.

Lost connections are retried, as fits have no effect until their outcome is committed. Trouble with
Nomad itself says nothing about a pipeline, so it cancels the run instead of failing fits. Check a
real cluster with `uv run poe nomad-test`.

## Language models

`llm.providers` reaches any provider through LangChain; the `Broker` admits requests to one
endpoint and retries lost, late or malformed answers. An abandoned request keeps its slot until
its connection ends. Every attempt is stored as an exchange with its settings, prompt identity,
text and outcome. `pipelines.generation` and `assistance` build requests and interpret
answers; neither decides anything alone. The verifier admits source, and the planner applies
judgments.

`assistance` turns answers into an ordinary specification: columns, domains and rules, each with a
recorded decision. Planning and search therefore do not know whether a person, a rule or a model
said something, and a run never asks twice. The first request is made from `Survey`, which has no
field for a value; later ones from `DataProfile`, which describes only columns found public.

`assistance.writing` has described components written, and `runs.authoring` gives it a container to try
them in and a person to ask. The name of such a component contains the digest of its content, so
plans, configurations and saved models refer to one exact source. It travels in the specification, the
request of a run and each job; only a worker ever imports it, from memory.

How generation ended is committed once per plan, so a resumed run neither asks again nor
switches source. Rejected revisions are kept, each naming the revision it repairs and the
request that wrote it. Cancelled generation is not an outcome and is repeated on resume.
Factories enter the search as they arrive, so admission order can differ between runs.

## Search

`Search.ask` proposes and `Search.tell` observes. A new proposal depends only on the settings,
the recorded proposals and the scores of closed batches, so there is no optimizer state to
save: resuming replays the record. Each proposal is stored in order, naming the strategy and
Optuna version that made it, before its configuration is admitted. The coordinator tells each
configuration's outcome once: its aggregate when every seed and fold is in, or none when it can
no longer have one. Failure is feedback and never a request for new source.

`planning.prioritization` asks a model which options to try first. The planner adds them to the
solver as assumptions while it samples the shortlist, then drops them, so a preference has no way
to admit or exclude a plan. `Search` turns the shortlist into a schedule: a turn is exploration or
not by its position alone, so the schedule needs no state either. Adaptive turns rank plans by the
scores of closed batches, which the record also holds.

Search is per plan, and plans share the budget by turns. There is no asynchronous mode and no
pruning, as no component exposes intermediate results yet.

## Finalization

`selection`, `final-model`, `test-started` and `final-evaluation` are write-once records
committed in that order, so a restart continues from the last one. `test-started` precedes
the first exposure of test features. Models are deserialized only inside workers.

## Revisions

`runs.revisions.draft` works out a derived run from a report alone, which is also what a preview
shows. An attempt is kept when its trial's identity is unchanged apart from the metric, and
when its retained predictions reproduce its recorded score; they are then scored again under
the current metric. Kept attempts name the run that executed them. Everything else is simply
absent, so the coordinator recovers the derived run like any interrupted one: there is no
second scheduler or store. Adaptive search needs no invalidation, as it is a function of
the rescored history.

A person's source is a `CodeRevision` whose parent is the one they started from, stored in the
same chain as generated revisions. `Lineage` records the original run, what changed and whether
the test could have been seen.

## Run lifecycle

The coordinator is the only SQLite writer, and an operating-system lock admits one per run.
An attempt is recorded before its work starts and finished in one transaction; a partial
unique index allows one running or accepted attempt per trial fold. Statuses, scores and
budget use are derived from those rows, never kept in separate counters. After a crash,
running attempts become `abandoned` and only unfinished folds run again.
