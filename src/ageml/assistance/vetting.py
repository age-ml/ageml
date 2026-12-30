"""What is wrong with the source of a component before anything runs it.

The source of a pipeline is compared with its plan, but nobody planned this one, so only its form
and its reach are checked: which modules it imports, and that it leaves files, processes and the
interpreter alone. The container it runs in is what enforces the latter; this finds honest mistakes
and gives a model a reason it can act on.
"""

import ast
from collections.abc import Iterable, Iterator

from ageml.components import Written

ALLOWED = """
numpy pandas scipy sklearn math re typing collections functools itertools datetime
warnings __future__
"""
BUILTINS = """
exec eval compile open input breakpoint globals locals vars __import__ __builtins__ exit
quit print delattr
"""
SPECIAL = frozenset(["__init__", "__name__", "__class__", "__sklearn_tags__", "__version__"])
REACHING = ("read_", "to_csv", "to_pickle", "to_parquet", "to_sql", "to_hdf", "to_excel", "to_json")
FILES = """
os sys io subprocess socket shutil builtins importlib ctypeslib load save savez savetxt
loadtxt genfromtxt fromfile tofile memmap save_model load_model system popen urlopen
"""
MAX_LINES = 400


def vet(item: Written, source: str, modules: Iterable[str] = ()) -> tuple[str, ...]:
    """The problems of a source for this component, which may import `modules` of its library."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as error:
        return (f"it is not Python: {error}",)
    if len(source.splitlines()) > MAX_LINES:
        return (f"it has more than {MAX_LINES} lines",)
    allowed = {*ALLOWED.split()} | {name.partition(".")[0] for name in modules}
    found = [*_outline(tree), *_reach(tree, allowed), *_shape(tree, item)]
    return tuple(dict.fromkeys(found))


def _outline(tree: ast.Module) -> Iterator[str]:
    """Importing a module must only define things."""
    for statement in tree.body:
        literal = isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)
        defines = isinstance(
            statement, ast.Import | ast.ImportFrom | ast.ClassDef | ast.FunctionDef
        )
        constant = isinstance(statement, ast.Assign | ast.AnnAssign) and not any(
            isinstance(inner, ast.Call) for inner in ast.walk(statement)
        )
        if not (literal or defines or constant):
            yield f"line {statement.lineno}: only imports, constants, functions and classes go here"


def _reach(tree: ast.Module, allowed: set[str]) -> Iterator[str]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            relative = isinstance(node, ast.ImportFrom) and node.level > 0
            source = [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            named = source or [alias.name for alias in node.names]
            for name in named:
                if relative or name.partition(".")[0] not in allowed:
                    yield f"line {node.lineno}: importing {name or 'this'} is not allowed"
            for alias in node.names:
                if source and (alias.name in FILES.split() or alias.name == "*"):
                    yield f"line {node.lineno}: importing {alias.name} is not allowed"
        elif isinstance(node, ast.Name) and node.id in BUILTINS.split():
            yield f"line {node.lineno}: {node.id} is not allowed"
        elif isinstance(node, ast.Attribute):
            if _hidden(node.attr) or node.attr in FILES.split() or node.attr.startswith(REACHING):
                yield f"line {node.lineno}: .{node.attr} is not allowed"
        elif isinstance(node, ast.Constant) and _hidden(str(node.value)):
            yield f"line {node.lineno}: {node.value!r} is not allowed"


def _hidden(name: str) -> bool:
    return name.startswith("__") and name not in SPECIAL


def _shape(tree: ast.Module, item: Written) -> Iterator[str]:
    """What scikit-learn asks of a class, as far as it can be read."""
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == item.class_name]
    if len(classes) != 1:
        yield f"define the class {item.class_name} once"
        return
    methods = {m.name: m for m in classes[0].body if isinstance(m, ast.FunctionDef)}
    does = "predict" if item.task else "transform"
    for name in ("__init__", "fit", does):
        if name not in methods:
            yield f"the class has no method {name}"
    if (fit := methods.get("fit")) and [a.arg for a in fit.args.args] != ["self", "X", "y"]:
        yield "fit must take X and y, and nothing else"
    if (constructor := methods.get("__init__")) is None:
        return
    arguments = constructor.args
    if arguments.vararg or arguments.kwarg or arguments.posonlyargs:
        yield "__init__ must name each parameter, without * or **"
    names = [a.arg for a in (*arguments.args[1:], *arguments.kwonlyargs)]
    if len(arguments.defaults) + sum(d is not None for d in arguments.kw_defaults) < len(names):
        yield "every parameter of __init__ needs a default"
    if missing := [name for name in item.parameters if name not in names]:
        yield f"__init__ lacks the parameters {', '.join(missing)}"
    if "random_state" in item.parameters:
        yield "random_state is set by AGE-ML and cannot be searched"
    for statement in constructor.body:
        if not _stores(statement, names):
            yield f"line {statement.lineno}: __init__ must only store each parameter as self.NAME"
    read = {
        node.attr
        for name, method in methods.items()
        if name != "__init__"
        for node in ast.walk(method)
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load)
    }
    if unused := [name for name in names if name not in read]:
        yield f"these parameters change nothing: {', '.join(unused)}"


def _stores(statement: ast.stmt, names: list[str]) -> bool:
    match statement:
        case ast.Assign(
            targets=[ast.Attribute(value=ast.Name(id="self"), attr=stored)], value=ast.Name(id=name)
        ):
            return stored == name and name in names
        case ast.Expr(value=ast.Constant(value=str())):
            return True
    return False
