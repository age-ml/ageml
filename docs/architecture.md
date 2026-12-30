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

| Boundary | Owns |
|---|---|
| domain | Immutable records, identities and outcomes |
| specification | Strict loading, domains, references, roles and rule semantics |
| planning | Bounded candidate production and independent validation |
| compilation | Registry, templates, source revisions and source verification |
| evaluation | Partitions, metrics, aggregation, selection and finalization |
| runtime | Budgets, trial lifecycle, search coordination and resume |
| adapters | Persistence, workers, providers, tracking and schedulers |
| api / cli | User operations through the same application services |

Create these modules as their first behavior arrives. Current modules:
defaults, settings, domain, factory (the data-free source contract), registry, specification, rules, planning,
compilation, verification, llm, generation, judgments, prioritization, search, evaluation, worker, backends, store, runtime, revisions, finalization, reports, api and tracking.
`import ageml` stays free of scientific dependencies; users import `ageml.api`.

Each run owns one directory: `state.sqlite` holds the authoritative records and
`artifacts/` the content-addressed files they reference, staged before the commit.

The coordinator owns local SQLite state and immutable artifact references. Tracking
is an observer. The benchmark repository consumes distributions through the public
API and owns campaigns, datasets, baselines and paper-specific analyses.

`tracking` projects finished evidence to MLflow. It depends on the reports, nothing depends on
it, and it keeps no state of its own: tags on the MLflow side say what was already sent.

## Source verification

`verification` reads factory source without executing it, walking the returned expression
beside its plan. It reports syntax, signature, imports, structure and bindings as pass, fail
or unknown, and all five must pass before a configuration is admitted. Only literal
compositions of registry components are readable; anything else is unknown. The source is
verified once per plan. Each trial then has its values and seeds read back from the
constructed estimator before fitting, and a result is accepted only if they match.

This is an admission check, not a sandbox: `LocalBackend` runs reviewed templates only.

Source written by a model is the template with its step expressions replaced, so a model can
vary neither the structure nor the surrounding code.

`settings` gives each setting one path, from which its option and environment variable follow.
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

## Language models

`llm.providers` reaches any provider through LangChain; the `Broker` admits requests to one endpoint and
retries lost, late or malformed answers. An abandoned request keeps its slot until its
connection ends. Every attempt is stored as an exchange with its settings, prompt identity,
text and outcome. `generation` and `judgments` build requests and interpret answers; neither
decides anything alone. The verifier admits source, and the planner applies judgments.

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

`prioritization` asks a model which options to try first. `planning` adds them to the solver as
assumptions while it samples the shortlist, then drops them, so a preference has no way to admit or
exclude a plan. `Search` turns the shortlist into a schedule: a turn is exploration or not by its
position alone, so the schedule needs no state either. Adaptive turns rank plans by the scores of
closed batches, which the record also holds.

Search is per plan, and plans share the budget by turns. There is no asynchronous mode and no
pruning, as no component exposes intermediate results yet.

## Finalization

`selection`, `final-model`, `test-started` and `final-evaluation` are write-once records
committed in that order, so a restart continues from the last one. `test-started` precedes
the first exposure of test features. Models are deserialized only inside workers.

## Revisions

`revisions.draft` works out a derived run from a report alone, which is also what a preview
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
