# Next development slice: S7, brokered LLM generation

S1-S6 of the [complete roadmap](reimplementation-plan.md) are in place: specifications,
planning, recovery, evaluation, source verification and container isolation.

S7 introduces the first source nobody has reviewed. `CodeRevision.origin` accepts only
`template` today; adding `llm` must come with a check that the coordinator refuses to execute
such a revision unless its backend has an `image`.
