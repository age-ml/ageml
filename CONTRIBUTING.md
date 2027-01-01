# Contributing

Use Python 3.12 and [uv](https://docs.astral.sh/uv):

~~~bash
uv sync --locked
uv run poe install-hooks   # checks before each commit and push
uv run poe test            # offline
uv run poe static-checks
~~~

Write the failing test first, and use [Conventional Commits](https://www.conventionalcommits.org).
[AGENTS.md](AGENTS.md) has the full conventions, and [the architecture](docs/architecture.md) says
where things belong. Experiments and baselines go to the
[benchmarks repository](https://github.com/age-ml/benchmarks).

## Worker image

Source written by a language model or a person runs only in a container. Build its image with Podman:

~~~bash
uv run poe worker-image    # makes localhost/ageml-worker
ageml run --data churn.csv --target churned --generation-source llm --image localhost/ageml-worker
~~~

Libraries that a specification names as a `runtime` go into an image of their own:

~~~bash
uv run python scripts/worker_image.py --tag localhost/ageml-xgboost --install xgboost==3.5.0
~~~

## More checks

~~~bash
uv run poe container-test  # needs the worker image
uv run poe nomad-test      # needs a Nomad cluster and its NOMAD_ variables
uv run poe provider-test   # needs AGEML_OLLAMA_URL and AGEML_OLLAMA_MODEL
uv run poe ci-coverage     # with branch coverage; also tests the built wheel
uv run poe coverage-report
~~~

## Continuous integration

The workflow is generated. Edit `gha.config.yaml`, then use the Node version in `package.json`:

~~~bash
npm ci
npx gha-gen generate
npx gha-gen check
~~~

Commit the configuration and the generated files together. See also the
[release policy](docs/releases.md).
