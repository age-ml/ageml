"""Static admission of factory source against its plan.

Source is never executed here. A small interpreter walks the factory's returned expression
next to the plan: what contradicts the plan fails, and what it cannot read is unknown.
"""

import ast
from typing import Any, Literal

from ageml.components import COLUMN_TRANSFORMER, COMPONENTS, component, pipeline_path
from ageml.domain import PipelinePlan, PlanNode, Record, digest

CHECKER = "plan-ast@1"
MAX_CHARACTERS = 200_000
MAX_NODES = 20_000
PIPELINES = {"sklearn.pipeline.Pipeline", "imblearn.pipeline.Pipeline"}
CONTRACT = {"ageml.factory.BuildContext", "ageml.factory.Estimator"}
IMPORTABLE = {item.path for item in COMPONENTS.values()} | PIPELINES | CONTRACT

type PropertyName = Literal["syntax", "signature", "imports", "structure", "bindings"]
PROPERTIES: tuple[PropertyName, ...] = (
    "syntax",
    "signature",
    "imports",
    "structure",
    "bindings",
)


class PropertyOutcome(Record):
    name: PropertyName
    outcome: Literal["pass", "fail", "unknown"]
    detail: str = ""


class VerificationReport(Record):
    """What was established about one source under one plan. Every property is required."""

    source_digest: str
    plan: str
    checker: str = CHECKER
    properties: tuple[PropertyOutcome, ...]

    @property
    def admitted(self) -> bool:
        return not self.findings

    @property
    def findings(self) -> tuple[str, ...]:
        """What stands in the way of admission."""
        return tuple(f"{p.name}: {p.detail}" for p in self.properties if p.outcome != "pass")


class _Finding(Exception):
    def __init__(self, name: PropertyName, outcome: Literal["fail", "unknown"], detail: str):
        super().__init__(detail)
        self.name, self.outcome, self.detail = name, outcome, detail


def verify(source: str, plan: PipelinePlan) -> VerificationReport:
    """Check syntax, signature, imports, plan structure and parameter ownership."""
    checker = _Checker(plan)
    try:
        checker.check(source)
    except _Finding as finding:
        checker.record(finding)
        # Later properties were not read to the end, so they cannot pass.
        for name in PROPERTIES[PROPERTIES.index(finding.name) + 1 :]:
            checker.record(_Finding(name, "unknown", "not reached"))
    return VerificationReport(
        source_digest=digest(source.encode()),
        plan=plan.fingerprint,
        properties=tuple(
            checker.findings.get(name, PropertyOutcome(name=name, outcome="pass"))
            for name in PROPERTIES
        ),
    )


class _Checker:
    def __init__(self, plan: PipelinePlan) -> None:
        self.plan = plan
        self.importable = IMPORTABLE | {component(node.candidate_id).path for node in plan.walk()}
        self.pipeline = pipeline_path(node.candidate_id for node in plan.walk())
        self.findings: dict[PropertyName, PropertyOutcome] = {}
        self.imported: dict[str, str] = {}
        self.locals: dict[str, ast.expr] = {}

    def record(self, finding: _Finding) -> None:
        """Keep the first finding about each property."""
        self.findings.setdefault(
            finding.name,
            PropertyOutcome(name=finding.name, outcome=finding.outcome, detail=finding.detail),
        )

    def check(self, source: str) -> None:
        if len(source) > MAX_CHARACTERS:
            raise _Finding("syntax", "fail", f"the source exceeds {MAX_CHARACTERS} characters")
        try:
            module = ast.parse(source)
        except (SyntaxError, ValueError, RecursionError, MemoryError) as error:
            raise _Finding("syntax", "fail", str(error)) from None
        if sum(1 for _ in ast.walk(module)) > MAX_NODES:
            raise _Finding("syntax", "fail", f"the source exceeds {MAX_NODES} syntax nodes")
        factory = self._factory(module)
        self._pipeline(self._returned(factory), self.plan.nodes)

    def _factory(self, module: ast.Module) -> ast.FunctionDef:
        factories = []
        for index, statement in enumerate(module.body):
            if isinstance(statement, ast.ImportFrom | ast.Import):
                self._import(statement)
            elif isinstance(statement, ast.FunctionDef):
                factories.append(statement)
            elif not (index == 0 and _is_docstring(statement)):
                self.record(_unknown("structure", statement, "top-level code"))
        named = [item for item in factories if item.name == "build_pipeline"]
        if len(named) != 1 or "build_pipeline" in self.imported:
            raise _Finding("signature", "fail", "define build_pipeline(context) exactly once")
        if len(factories) > 1:
            self.record(_unknown("structure", factories[0], "a helper function"))
        (factory,) = named
        arguments = factory.args
        plain = (
            [argument.arg for argument in arguments.args] == ["context"]
            and not (arguments.posonlyargs or arguments.kwonlyargs or arguments.defaults)
            and arguments.vararg is None
            and arguments.kwarg is None
            and not factory.decorator_list
            and not factory.type_params
        )
        annotations = (arguments.args[0].annotation if arguments.args else None, factory.returns)
        if not plain or not all(a is None or isinstance(a, ast.Name) for a in annotations):
            raise _Finding("signature", "fail", "the factory must be plain build_pipeline(context)")
        return factory

    def _import(self, statement: ast.ImportFrom | ast.Import) -> None:
        for alias in statement.names:
            module = statement.module if isinstance(statement, ast.ImportFrom) else None
            path = f"{module}.{alias.name}" if module else alias.name
            relative = isinstance(statement, ast.ImportFrom) and statement.level > 0
            if relative or module is None or path not in self.importable:
                detail = f"line {statement.lineno}: {path} is not an approved import"
                self.record(_Finding("imports", "fail", detail))
                continue
            self.imported[alias.asname or alias.name] = path

    def _returned(self, factory: ast.FunctionDef) -> ast.expr:
        """Follow single assignments of local names down to the returned expression."""
        body = factory.body[1:] if _is_docstring(factory.body[0]) else factory.body
        for statement in body[:-1]:
            if not (
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and isinstance(target := statement.targets[0], ast.Name)
                and target.id not in {"context", *self.imported, *self.locals}
            ):
                raise _unknown("structure", statement, "this statement")
            self.locals[target.id] = self._resolve(statement.value)
        last = body[-1] if body else factory
        if not isinstance(last, ast.Return) or last.value is None:
            raise _unknown("structure", last, "a factory that does not end by returning")
        return last.value

    def _resolve(self, expression: ast.expr) -> ast.expr:
        if isinstance(expression, ast.Name) and expression.id in self.locals:
            return self.locals[expression.id]
        return expression

    def _construction(self, expression: ast.expr) -> tuple[str, ast.Call]:
        """The approved class an expression constructs, with its call."""
        call = self._resolve(expression)
        if (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id in self.imported
        ):
            return self.imported[call.func.id], call
        raise _unknown("structure", call, "an expression that does not construct a component")

    def _entries(self, path: str, expression: ast.expr, width: int) -> list[list[ast.expr]]:
        """The literal (name, ...) tuples of a composite, which takes nothing else."""
        actual, call = self._construction(expression)
        if actual != path:
            raise _Finding("structure", "fail", f"line {call.lineno}: expected {path}")
        if call.keywords:
            detail = f"line {call.lineno}: {path} takes no options"
            self.record(_Finding("bindings", "fail", detail))
        listed = self._resolve(call.args[0]) if len(call.args) == 1 else None
        if not isinstance(listed, ast.List | ast.Tuple):
            raise _unknown("structure", call, "a composite without a literal list")
        entries = []
        for element in map(self._resolve, listed.elts):
            if not isinstance(element, ast.Tuple) or len(element.elts) != width:
                raise _unknown("structure", element, "a composite entry")
            entries.append(element.elts)
        return entries

    def _pipeline(self, expression: ast.expr, nodes: tuple[PlanNode, ...]) -> None:
        entries = self._entries(self.pipeline, expression, 2)
        self._names(expression, [entry[0] for entry in entries], [node.node_id for node in nodes])
        for (_, value), node in zip(entries, nodes, strict=True):
            if node.candidate_id == COLUMN_TRANSFORMER:
                self._routes(value, node)
            else:
                self._component(value, node)

    def _routes(self, expression: ast.expr, node: PlanNode) -> None:
        entries = self._entries(component(COLUMN_TRANSFORMER).path, expression, 3)
        routes = node.routes
        self._names(expression, [entry[0] for entry in entries], [r.route_id for r in routes])
        for (_, value, columns), route in zip(entries, routes, strict=True):
            kind = self._context_call(columns, "columns")
            if kind is None:
                raise _unknown("structure", columns, "a column selection")
            if kind != route.columns:
                detail = f"line {columns.lineno}: route {route.route_id} receives {kind} columns"
                raise _Finding("structure", "fail", detail)
            if route.nodes:
                self._pipeline(value, route.nodes)
            elif not (isinstance(value, ast.Constant) and value.value == "passthrough"):
                detail = f"line {value.lineno}: route {route.route_id} must pass through"
                raise _Finding("structure", "fail", detail)

    def _names(self, where: ast.expr, actual: list[ast.expr], expected: list[str]) -> None:
        names = [item.value if isinstance(item, ast.Constant) else None for item in actual]
        if None in names:
            raise _unknown("structure", where, "a computed step name")
        if names != expected:
            detail = f"line {where.lineno}: steps are {names}, the plan has {expected}"
            raise _Finding("structure", "fail", detail)

    def _component(self, expression: ast.expr, node: PlanNode) -> None:
        declared = component(node.candidate_id)
        path, call = self._construction(expression)
        if path != declared.path:
            detail = f"line {call.lineno}: {node.node_id} constructs {path}, not {declared.path}"
            raise _Finding("structure", "fail", detail)
        try:
            self._bindings(call, node)
        except _Finding as finding:
            self.record(finding)

    def _bindings(self, call: ast.Call, node: PlanNode) -> None:
        """Parameters come only from the node's own context arguments and registry constants."""
        fixed: dict[str, Any] = {}
        owners = []
        for keyword in call.keywords:
            if keyword.arg is None:
                owners.append(self._context_call(keyword.value, "arguments"))
                continue
            try:
                fixed[keyword.arg] = ast.literal_eval(keyword.value)
            except (ValueError, TypeError, RecursionError):
                raise _unknown("bindings", keyword.value, "a computed argument") from None
        if None in owners:
            raise _unknown("bindings", call, "an unpacked mapping")
        if call.args or owners != [node.node_id]:
            detail = f"line {call.lineno}: bind {node.node_id} with **context.arguments only"
            raise _Finding("bindings", "fail", detail)
        expected = dict(component(node.candidate_id).fixed)
        if {k: repr(v) for k, v in fixed.items()} != {k: repr(v) for k, v in expected.items()}:
            detail = f"line {call.lineno}: {node.node_id} must fix exactly {expected}, not {fixed}"
            raise _Finding("bindings", "fail", detail)

    def _context_call(self, expression: ast.expr, method: str) -> str | None:
        """The literal argument of `context.<method>("...")`, or None for anything else."""
        match self._resolve(expression):
            case ast.Call(
                func=ast.Attribute(value=ast.Name(id="context"), attr=name),
                args=[ast.Constant(value=str(argument))],
                keywords=[],
            ) if name == method:
                return argument
        return None


def _is_docstring(statement: ast.stmt) -> bool:
    return (
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Constant)
        and isinstance(statement.value.value, str)
    )


def _unknown(name: PropertyName, node: Any, what: str) -> _Finding:
    return _Finding(name, "unknown", f"line {node.lineno}: cannot verify {what}")
