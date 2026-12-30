# Next development slice: S10, the supported classical product

S1-S9 of the [complete roadmap](reimplementation-plan.md) are in place, and so is S10's
[catalog](specification.md#catalog) with its default specification, [MLflow view](api.md#mlflow),
[API reference](api.md) and [migration guide](migration.md).
[Settings](specification.md#settings) from options and environment, repeated experiments and
[clustering](specification.md#clustering) go beyond the original plan. The
[benchmarks](https://github.com/age-ml/benchmarks) consume the library from `develop`. S10 still
needs their full campaign and the release itself.

Left open by S7: providers other than Ollama were tested against stubs, never against the real
services, and natural-language explanations of finished runs are not implemented.

E4 was brought forward: [plan prioritization](specification.md#prioritizing-plans) is in place and
off by default. E1, E2 and E3 have not been started.
