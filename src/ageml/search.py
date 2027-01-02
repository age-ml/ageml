"""Concrete parameter assignments proposed for admissible plans, through one ask/tell contract."""

import hashlib
import itertools
import math
import random
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from typing import TYPE_CHECKING

from ageml.domain import Binding, Choices, Domain, ParameterDomain, PipelinePlan, Record, Value
from ageml.specification import SearchPolicy

if TYPE_CHECKING:
    from optuna.distributions import BaseDistribution

LEARNING = ("tpe", "guided")  # the strategies that ask Optuna
DRAWS = 100  # repeated draws before the first unseen assignment is taken in order


class Proposal(Record):
    plan: PipelinePlan
    bindings: tuple[Binding, ...]
    proposer: str = "explicit"


type Key = tuple[str, str]


def identify(plan: str, bindings: tuple[Binding, ...]) -> Key:
    """What makes a proposal new; `repr` keeps 1, 1.0 and True apart."""
    return plan, repr(bindings)


class Search:
    """Proposes assignments for each plan in turn, from recorded history alone.

    Every new proposal is a function of the settings, the proposals so far and the
    observations of earlier batches. A resumed search therefore continues as the
    interrupted one would have, whatever order the work finished in.
    """

    def __init__(
        self,
        plans: Sequence[PipelinePlan],
        policy: SearchPolicy,
        seed: int,
        *,
        greater_is_better: bool,
        recorded: Iterable[Proposal] = (),
        shortlist: Sequence[str] = (),
    ) -> None:
        self.policy, self.seed, self.greater_is_better = policy, seed, greater_is_better
        self.shortlist = shortlist
        self.proposer = f"{policy.strategy}@1"
        if policy.strategy == "grid":
            for declared in (d for plan in plans for d in plan.domains):
                if not isinstance(declared.domain, Choices):
                    message = "is a range, which a grid cannot enumerate; use random or tpe search"
                    raise ValueError(f"{declared.key} {message}")
        elif policy.strategy in LEARNING:
            try:
                import optuna
            except ImportError as error:
                message = f"{policy.strategy} search needs Optuna: install age-ml[tpe]"
                raise ValueError(message) from error
            self.proposer = f"tpe@optuna-{optuna.__version__}"
        self.plans = {plan.fingerprint: plan for plan in plans}
        self.orders = {name: _enumerate(plan) for name, plan in self.plans.items()}
        self.history: list[tuple[Key, Proposal]] = []
        self.seen: set[Key] = set()
        self.scores: dict[Key, float | None] = {}
        self.partial: dict[Key, tuple[int, float]] = {}  # folds and mean of those given up
        for proposal in recorded:
            self._add(proposal)
        self.offered = deque(self.history)

    def ask(self) -> Proposal | None:
        """The next proposal, or None when none is left or the current batch is unfinished."""
        adaptive = self.policy.turns == "adaptive"
        learning = (
            adaptive or self.policy.strategy in LEARNING or self.policy.first_folds is not None
        )
        while self.offered:
            position = len(self.history) - len(self.offered)
            if self.policy.first_folds is not None and not self._closed(position):
                return None
            key, proposal = self.offered.popleft()
            if key not in self.scores:
                return proposal
        batch = self.policy.batch if learning else 1
        closed = len(self.history) - len(self.history) % batch
        if learning and not self._closed(closed):
            return None
        counts = dict.fromkeys(self.plans, 0)
        for (name, _), _ in self.history:
            if name in counts:
                counts[name] += 1
        ranks = self._ranks(closed) if adaptive else dict.fromkeys(self.plans, 1)
        # The least of these comes next, so turns are shared in proportion to 1 / rank.
        used = {name: count * ranks[name] for name, count in counts.items()}
        exploring = self._exploring(len(self.history))
        order = sorted(  # stable: ties keep plan order
            counts,
            key=lambda name: (
                (used[name], name in self.shortlist)
                if exploring
                else (name not in self.shortlist, used[name])
            ),
        )
        for name in order:
            bindings = self._propose(name, counts[name], closed)
            if bindings is not None:
                proposal = Proposal(
                    plan=self.plans[name], bindings=bindings, proposer=self.proposer
                )
                self._add(proposal)
                return proposal
            del self.plans[name]  # its space is covered
        return None

    def _closed(self, position: int) -> bool:
        """Whether every batch before that of a position has all its answers."""
        start = position - position % self.policy.batch
        return all(key in self.scores for key, _ in self.history[:start])

    def rival(self, proposal: Proposal) -> Proposal | None:
        """The best of the batches before that of a proposal, whatever else has finished since."""
        keys = [key for key, _ in self.history]
        position = keys.index(identify(proposal.plan.fingerprint, proposal.bindings))
        sign = 1 if self.greater_is_better else -1
        earlier = self.history[: position - position % self.policy.batch]
        scored = [(sign * s, p) for k, p in earlier if (s := self.scores.get(k)) is not None]
        return max(scored, key=lambda pair: pair[0])[1] if scored else None

    def _ranks(self, closed: int) -> dict[str, int]:
        """Place plans by their best score in closed batches; equal ones share a place."""
        sign = 1 if self.greater_is_better else -1
        best = dict.fromkeys(self.plans, -math.inf)  # also when nothing worked
        for key, _ in self.history[:closed]:
            if key[0] in best and (score := self.scores[key]) is not None:
                best[key[0]] = max(best[key[0]], sign * score)
        return {name: 1 + sum(s > mine for s in best.values()) for name, mine in best.items()}

    def _exploring(self, turn: int) -> bool:
        """Spread the exploration share evenly, by position alone, so that resuming agrees."""
        share = self.policy.exploration
        return math.floor((turn + 1) * share) > math.floor(turn * share)

    def tell(self, proposal: Proposal, score: float | None) -> None:
        """Report the aggregate of a complete group, or None if it can never have one."""
        self.scores[identify(proposal.plan.fingerprint, proposal.bindings)] = score

    def give_up(self, proposal: Proposal, folds: int, mean: float) -> None:
        """Report a proposal that was stopped: worse than complete ones, but not all alike."""
        self.tell(proposal, None)
        self.partial[identify(proposal.plan.fingerprint, proposal.bindings)] = folds, mean

    def drop(self, plan: str) -> None:
        """Stop proposing a plan that cannot run; what it was waiting for will not come."""
        self.plans.pop(plan, None)
        for key, _ in self.history:
            if key[0] == plan:
                self.scores.setdefault(key, None)

    def _add(self, proposal: Proposal) -> None:
        key = identify(proposal.plan.fingerprint, proposal.bindings)
        self.history.append((key, proposal))
        self.seen.add(key)

    def _propose(self, name: str, index: int, closed: int) -> tuple[Binding, ...] | None:
        domains = self.plans[name].domains
        if self.policy.strategy != "grid":
            coordinates = f"{self.seed}\n{name}\n{index}".encode()
            seed = int.from_bytes(hashlib.sha256(coordinates).digest()[:4])
            generator = random.Random(seed)
            for draw in range(DRAWS):
                if draw == 0 and self.policy.strategy in LEARNING:
                    values = self._estimate(name, seed, closed)
                else:
                    values = tuple(_draw(d.domain, generator) for d in domains)
                bindings = _bind(domains, values)
                if identify(name, bindings) not in self.seen:
                    return bindings
        ordered = (_bind(domains, values) for values in self.orders[name])
        return next((b for b in ordered if identify(name, b) not in self.seen), None)

    def _estimate(self, name: str, seed: int, closed: int) -> tuple[Value, ...]:
        """Ask Optuna's TPE, given the closed batches and what is still pending."""
        import optuna
        from optuna.trial import TrialState, create_trial

        domains = self.plans[name].domains
        distributions = {str(i): _distribution(d.domain) for i, d in enumerate(domains)}
        verbosity = optuna.logging.get_verbosity()
        optuna.logging.set_verbosity(optuna.logging.WARNING)  # it announces every new study
        try:
            study = optuna.create_study(
                sampler=optuna.samplers.TPESampler(seed=seed, constant_liar=True),
                direction="maximize" if self.greater_is_better else "minimize",
            )
        finally:
            optuna.logging.set_verbosity(verbosity)
        for position, (key, proposal) in enumerate(self.history):
            if key[0] != name:
                continue
            score = self.scores.get(key) if position < closed else None
            if position >= closed:
                state = TrialState.RUNNING
            elif score is None:
                # Optuna ignores failed trials but ranks unmeasured pruned ones below any score.
                state = TrialState.PRUNED
            else:
                state = TrialState.COMPLETE
            params = {
                str(i): _encode(d.domain, binding.value)
                for i, (d, binding) in enumerate(zip(domains, proposal.bindings, strict=True))
            }
            study.add_trial(
                create_trial(
                    state=state,
                    value=score,
                    params=params,
                    distributions=distributions,
                    intermediate_values=dict([self.partial[key]])
                    if state == TrialState.PRUNED and key in self.partial
                    else {},
                )
            )
        chosen = study.ask(fixed_distributions=distributions).params
        return tuple(
            d.domain.values[chosen[str(i)]] if isinstance(d.domain, Choices) else chosen[str(i)]
            for i, d in enumerate(domains)
        )


def _bind(domains: tuple[ParameterDomain, ...], values: tuple[Value, ...]) -> tuple[Binding, ...]:
    return tuple(Binding(key=d.key, value=v) for d, v in zip(domains, values, strict=True))


def _enumerate(plan: PipelinePlan) -> Iterator[tuple[Value, ...]]:
    """Every assignment in declared order; nothing when a real interval makes that impossible."""
    axes: list[Iterable[Value]] = []
    for declared in plan.domains:
        domain = declared.domain
        if isinstance(domain, Choices):
            axes.append(domain.values)
        elif isinstance(domain.low, int) and isinstance(domain.high, int):
            axes.append(range(domain.low, domain.high + 1))
        else:
            return
    yield from itertools.product(*axes)


def _draw(domain: Domain, generator: random.Random) -> Value:
    if isinstance(domain, Choices):
        return generator.choice(domain.values)
    low, high = domain.low, domain.high
    if isinstance(low, int) and isinstance(high, int):
        if not domain.log:
            return generator.randint(low, high)
        # Half a unit on both sides gives the end points their share before rounding.
        drawn = math.exp(generator.uniform(math.log(low - 0.5), math.log(high + 0.5)))
        return min(max(round(drawn), low), high)
    if domain.log:
        drawn = math.exp(generator.uniform(math.log(low), math.log(high)))
    else:
        drawn = generator.uniform(low, high)
    return min(max(drawn, low), high)


def _distribution(domain: Domain) -> "BaseDistribution":
    from optuna.distributions import (
        CategoricalDistribution,
        FloatDistribution,
        IntDistribution,
    )

    if isinstance(domain, Choices):
        # Positions stand for values, which Optuna would conflate (1 and True) or refuse (tuples).
        return CategoricalDistribution(range(len(domain.values)))
    if isinstance(domain.low, int) and isinstance(domain.high, int):
        return IntDistribution(domain.low, domain.high, log=domain.log)
    return FloatDistribution(domain.low, domain.high, log=domain.log)


def _encode(domain: Domain, value: Value) -> Value:
    if isinstance(domain, Choices):
        return [repr(choice) for choice in domain.values].index(repr(value))
    return value
