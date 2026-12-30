# Language models

A specification says what is allowed. Much of what it leaves open takes experience: is this code a
quantity, which values are worth trying on so few rows, does "long tails" describe this table? A
language model helps there. It is on by default, and everything also works without one.

~~~bash
ollama pull gemma4:31b                       # the default model, on this machine
ageml run --data churn.csv --target churned
~~~

If the model cannot be reached when a command starts, AGE-ML says why and goes on without it. It
then uses fixed rules and the usual values, and rules written in words have no effect.
[Any other provider](specification.md#providers) works too.

## What it does

| Question | What a model may do | What it may not |
|---|---|---|
| What is each column? | Settle what the rules left in doubt: a number that is a code, a class that has an order | Leave a column out, or split by group or time. It only raises the doubt, and you decide |
| Which task is it? | Settle it if the target allows two | Contradict the target or `--task` |
| Which values to try? | Fill in what the specification leaves `auto` | Change values you wrote, or give illegal ones |
| What does this rule mean here? | Turn a rule in words into conditions on steps and candidates | Name a step or candidate that is not there |
| What comes first? | Order plans ([details](specification.md#prioritizing-plans)) | Admit or exclude one |
| How is it written? | Write the source, only if [asked to](specification.md#language-models) | Escape verification or its container |

Answers about columns, task and rules count only at a confidence of 0.7 or more. One that is malformed, late or beyond
`budget.llm_requests` counts as no answer. With `--strict`, a model settles nothing about columns
and task. What you state always wins.

Up to five short requests are made before the first fit, whatever the size of the budget. Repeats
share the first; the others depend on which rows are set aside for the test. Ollama models are told not to reason at length first (`llm.thinking: false`),
since that takes minutes.

## What it sees

Names always, values only if they are harmless:

1. The first request holds column names, types and counts, and no value. The model says for each
   column whether its values are public, private or doubtful.
2. Local checks look at the values, and can only make a column private: e-mail and network
   addresses, telephone, card and account numbers, and text that differs in nearly every row.
3. A doubtful column is asked about if someone is there to answer. Otherwise it is private.
4. Later requests describe public columns in summary: quantiles, skewness, frequent categories.
   Categories with fewer than five rows are left out. No request holds a whole row, or anything
   computed from test rows.

`--public COLUMNS` and `--private COLUMNS` decide for you, and `--assistance-values never` keeps
all summaries at home. Column names, their number and the number of rows are always sent, so turn
assistance off if those are confidential. The local checks recognize common formats, not every secret.

## In a specification

~~~yaml
version: 1
pipeline: [scaling, classification]
steps:
  scaling: {optional: true, candidates: {standard_scaler: , robust_scaler: }}
  classification:
    candidates:
      random_forest_classifier: auto                  # all its usual parameters
      hist_gradient_boosting_classifier:
        learning_rate: {low: 0.01, high: 0.3, log: true}
        max_leaf_nodes: auto                          # this one only
constraints:
  long-tails: With long tails, prefer the robust scaler.
  few-rows: {describe: "With a few hundred rows, avoid boosting.", soft: true}
~~~

`auto` stands for the usual values of the catalog, which a model may replace after looking at the
dataset. A list stays a list and an interval stays an interval.

A rule can be a sentence. The model says whether it applies to this dataset and what it then requires or
forbids, and the solver enforces that like any other rule. One that was not understood has no
effect, and the report lists it as unresolved. Use [conditions](specification.md#constraints) for
what must hold in any case.

## Review it, then do without

~~~bash
ageml inspect --data churn.csv --target churned --save dataset.yaml --save-spec specification.yaml
ageml run --data churn.csv --dataset dataset.yaml --spec specification.yaml --assistance-mode off
~~~

The saved files hold the answers as plain columns, values and rules, to be read, corrected and kept
under version control. They need no model any more. A run also records each request and answer.

## Turn it down

| Setting | Values |
|---|---|
| `assistance.mode` | `auto` (default); `off`; `required` fails if the model is unreachable or a rule in words stays unresolved |
| `assistance.columns` | `false` leaves columns and task to fixed rules. All columns are then private unless you say otherwise |
| `assistance.values` | `public` (default) or `never` |
| `assistance.ranges` | `false` keeps the usual values |
| `assistance.rules` | `false` leaves rules in words and `semantic` conditions unresolved |
| `search.prioritizer` | `none` gives all plans the same priority |

Each is also an [option and an environment variable](specification.md#settings), such as
`--assistance-mode off` or `AGEML_ASSISTANCE_MODE=off`.
