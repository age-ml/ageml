# AGE-ML

A clean reimplementation of specification-driven agentic AutoML.

Implemented so far: one explicit, template-built classification pipeline, executed and
persisted through the public Python API (roadmap stage S1).

~~~python
from pathlib import Path

from ageml.api import load_run, run
from ageml.domain import EvaluationPlan, PipelinePlan, PlanNode

result = run(
    frame,  # a pandas DataFrame
    target="label",
    plan=PipelinePlan(
        task="classification",
        nodes=(
            PlanNode(node_id="imputer", candidate_id="simple_imputer@1"),
            PlanNode(node_id="scaler", candidate_id="standard_scaler@1"),
            PlanNode(node_id="classifier", candidate_id="logistic_regression@1"),
        ),
    ),
    evaluation=EvaluationPlan(metric="accuracy", split_seed=7),
    runs_dir=Path("runs"),
)
print(result.trial_result.score)  # validation evidence; test rows stay reserved
assert load_run(result.directory) == result
~~~

## Develop

Use Python 3.12 and uv:

~~~bash
uv sync --locked
uv run ageml --help
uv run ageml --version
uv run python -m ageml --version
~~~

The console and module entry points use the same main function. Invoking the CLI
without arguments displays help.

~~~bash
uv run poe test
uv run poe static-checks
uv run poe ci-coverage
uv run poe coverage-report
uv build
~~~

ci-coverage runs the offline tests with branch coverage and checks the built wheel
in a fresh runtime-only environment outside the checkout.

Local hooks can be installed with:

~~~bash
uv run poe install-hooks
~~~

## Design and next work

- [Architecture](docs/architecture.md): ownership, boundaries and scientific contracts.
- [Complete reimplementation plan](docs/reimplementation-plan.md): ordered TDD stages.
- [Next slice](docs/next-step.md): strict specifications and qualified bindings.
- [Provenance](docs/provenance.md) and [reuse ledger](docs/reuse-ledger.md).
- [Release policy](docs/releases.md).

Library implementation belongs here. Campaigns, dataset downloads, baselines, analyses
and paper assets belong in the separate benchmarks repository.

Introduce modules and dependencies as their first tested behavior arrives. Templates,
LLM generation and human revisions will share one source and execution contract.

## Generated CI

gha.config.yaml is authoritative. Use the Node toolchain selected by package.json:

~~~bash
npm ci
npx gha-gen generate
npx gha-gen check
~~~

Commit the configuration and generated outputs together. The initial workflow targets
Python 3.12 on Linux, Windows and macOS. Publication is disabled because the release
mapping is absent. GitHub remotes and organization settings are deliberately unset.

## License

Apache-2.0; see LICENSE. Template attribution is preserved in the provenance record.
