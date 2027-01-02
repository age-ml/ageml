"""Settings of a specification, with their defaults."""

from typing import Annotated, Literal

from pydantic import Field, model_validator

from ageml import defaults
from ageml.domain import Duration, Record


class Budget(Record):
    """Bounds on work; a trial is one configuration under one estimator seed."""

    trials: int = Field(default=defaults.TRIALS, ge=1)
    fits: int | None = Field(default=defaults.FITS, ge=1)
    max_time: Duration | None = Field(default=defaults.MAX_TIME, gt=0)
    plans: Annotated[int, Field(ge=1)] | None = defaults.PLANS
    max_planning_time: Duration = Field(default=defaults.MAX_PLANNING_TIME, gt=0)
    llm_requests: int = Field(default=defaults.LLM_REQUESTS, ge=1)  # retries and repairs included


class Seeds(Record):
    planning: int = defaults.PLANNING_SEED
    search: int = defaults.SEARCH_SEED
    estimator: tuple[Annotated[int, Field(ge=0)], ...] = Field(
        default=defaults.ESTIMATOR_SEEDS, min_length=1
    )
    final: Annotated[int, Field(ge=0)] | None = defaults.FINAL_SEED
    repeats: int = Field(default=defaults.REPEATS, ge=1)  # whole experiments, each reseeded

    @model_validator(mode="after")
    def _distinct(self) -> "Seeds":
        if len(set(self.estimator)) < len(self.estimator):
            raise ValueError("estimator seeds must be distinct")
        return self


class Execution(Record):
    """Local resources. Only infrastructure failures are retried."""

    workers: int = Field(default=defaults.WORKERS, ge=1)
    threads: int = Field(default=defaults.THREADS, ge=1)
    max_fit_time: Duration = Field(default=defaults.MAX_FIT_TIME, gt=0)
    max_attempts: int = Field(default=defaults.FIT_ATTEMPTS, ge=1)


class SearchPolicy(Record):
    """How values are chosen. Learning happens only between batches, so choices are repeatable."""

    # `guided` is tpe with adaptive turns and early stopping, unless these are declared.
    strategy: Literal["grid", "random", "tpe", "guided"] = defaults.SEARCH_STRATEGY
    batch: int = Field(default=defaults.SEARCH_BATCH, ge=1)  # configurations between learning
    # adaptive: more for plans that score well
    turns: Literal["equal", "adaptive"] | None = defaults.TURNS
    prioritizer: Literal["none", "llm"] = defaults.PRIORITIZER  # who says what to try first
    # Preferred plans at most; none for as many as exploration allows.
    shortlist: Annotated[int, Field(ge=1)] | None = defaults.SHORTLIST
    exploration: float = Field(
        default=defaults.EXPLORATION, gt=0, le=1
    )  # share of turns for all plans
    # Folds after which a configuration clearly worse than the best is given up.
    # Left out of records when unset, or the digests of older runs would not match.
    stop_after: Annotated[int, Field(ge=2)] | Literal["never"] | None = Field(
        default=defaults.STOP_AFTER, exclude_if=lambda value: value is None
    )

    def settled(self, fits: int) -> "SearchPolicy":
        """With what the strategy implies, for configurations of so many fits."""
        guided = self.strategy == "guided"
        worthwhile = guided and fits > defaults.GUIDED_STOP_AFTER
        return self.model_copy(
            update={
                "turns": self.turns or ("adaptive" if guided else "equal"),
                "stop_after": self.stop_after
                or (defaults.GUIDED_STOP_AFTER if worthwhile else None),
            }
        )

    @property
    def first_folds(self) -> int | None:
        """How many folds come before the comparison with the best, if there is one."""
        return self.stop_after if isinstance(self.stop_after, int) else None


class GenerationPolicy(Record):
    """Who writes the factories. LLM source runs only in an isolating backend."""

    source: Literal["template", "llm"] = defaults.SOURCE
    repairs: int = Field(default=defaults.REPAIRS, ge=0)
    # Components a model wrote enter a pipeline after a person's approval, or after checks alone.
    approval: Literal["person", "checks"] = defaults.APPROVAL
    judge: str | None = defaults.JUDGE  # another model of the same provider, to review them


class Assistance(Record):
    """What a language model helps with. All of it has a fallback, so no run depends on it."""

    mode: Literal["auto", "off", "required"] = defaults.ASSISTANCE
    columns: bool = defaults.ASSIST_COLUMNS  # their kinds and the task, when rules are in doubt
    values: Literal["public", "never"] = defaults.ASSIST_VALUES  # whose values it may see
    ranges: bool = defaults.ASSIST_RANGES  # of parameters declared `auto`
    rules: bool = defaults.ASSIST_RULES  # written in plain language
