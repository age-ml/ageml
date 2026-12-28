# Next development slice: S6, isolated execution

Static source verification and per-trial binding checks are in place. The rest of S6 in the
[complete roadmap](reimplementation-plan.md) is the container backend: read-only mounts of
permitted data, owned scratch space, resource limits and no network, required before any
LLM-generated or human-edited source runs. Its tests must exercise a real container runtime,
in an integration gate separate from the offline suite.
