# Next development slice: S1

Implement one deterministic classification pipeline through the public Python API.
Use the [complete roadmap](reimplementation-plan.md) as the design contract.

## Write the acceptance test first

Use a tiny local numeric dataset, an explicit imputer/scaler/classifier plan and one
reviewed construction template. The test must establish that:

- The factory constructs an unfitted estimator without receiving rows or labels.
- AGE-ML reserves independent test data and fits learned steps only on training data.
- The result identifies its validation score as selection evidence.
- The run preserves source, plan, qualified parameters, data/split identities and seeds.
- Identical scientific inputs retain fingerprints; execution IDs remain unique.
- The example runs from an installed wheel without providers or tracking services.

Observe the intended failure, implement the smallest complete path, refactor, then
run the offline suite, static checks and wheel smoke before committing.

## Introduce only what that path uses

Add the first immutable records, one template, trusted local execution, host scoring
and minimal SQLite/artifact persistence. Keep parameter ownership structural and
workspaces owned by the run from the first implementation.

Add runtime dependencies through uv when the slice first requires them. For property
tests in S3, add Hypothesis through uv rather than preloading it during S0.

The CLI gains execution commands when the underlying API behavior exists. Planning,
LLM generation and remote execution follow their ordered roadmap stages.
