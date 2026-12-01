"""Finite source browsing and arithmetic-file editing tools for Workbench v2."""

import ast
import copy
import operator
import re

OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
}
TESTS = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
}


def tariff_expression(source):
    """Parse one small arithmetic function as data; no Python code is executed."""
    if not isinstance(source, str) or len(source) > 1500:
        raise ValueError("Source exceeds the arithmetic file limit")
    try:
        tree = ast.parse(source)
    except (SyntaxError, RecursionError, ValueError) as error:
        raise ValueError("Invalid source") from error
    if (
        len(list(ast.walk(tree))) > 72
        or len(tree.body) != 1
        or not isinstance(tree.body[0], ast.FunctionDef)
    ):
        raise ValueError("Only one bounded arithmetic function is supported")
    f = tree.body[0]
    if (
        f.name != "tariff"
        or f.decorator_list
        or f.returns
        or f.args.defaults
        or f.args.kw_defaults
        or f.args.kwonlyargs
        or f.args.posonlyargs
        or f.args.vararg
        or f.args.kwarg
        or len(f.args.args) != 1
        or f.args.args[0].arg != "units"
        or f.args.args[0].annotation
        or len(f.body) != 1
        or not isinstance(f.body[0], ast.Return)
    ):
        raise ValueError("Expected def tariff(units) with a single return")
    return f.body[0].value


def tariff_at(expr, units):
    """Interpret an arithmetic expression with bounded input, literal and intermediate values."""

    def value(node):
        if (
            isinstance(node, ast.Constant)
            and type(node.value) is int
            and abs(node.value) <= 10000
        ):
            result = node.value
        elif isinstance(node, ast.Name) and node.id == "units":
            result = units
        elif isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            result = OPERATORS[type(node.op)](value(node.left), value(node.right))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"min", "max"}
            and len(node.args) == 2
            and not node.keywords
        ):
            vals = [value(arg) for arg in node.args]
            result = (min if node.func.id == "min" else max)(vals)
        elif (
            isinstance(node, ast.IfExp)
            and isinstance(node.test, ast.Compare)
            and len(node.test.ops) == 1
            and type(node.test.ops[0]) in TESTS
        ):
            condition = TESTS[type(node.test.ops[0])](
                value(node.test.left), value(node.test.comparators[0])
            )
            result = value(node.body if condition else node.orelse)
        else:
            raise ValueError("Expression is outside the arithmetic grammar")
        if type(result) is not int or abs(result) > 10_000_000:
            raise ValueError("Arithmetic range exceeded")
        return result

    return value(expr)


def run_suite(source, examples):
    """Run visible test cases through the bounded grammar without shell, exec, eval or imports."""
    try:
        expr = tariff_expression(source)
        rows = [
            {"input": x, "expected": y, "actual": tariff_at(expr, x)}
            for x, y in examples
        ]
    except (ValueError, TypeError, ArithmeticError, RecursionError):
        return {"error": "unsupported or invalid arithmetic function"}
    return {
        "passing": sum(r["expected"] == r["actual"] for r in rows),
        "total": len(rows),
        "tests": rows,
    }


def execute(state, name, args):
    """Search the frozen pages or interact with the local arithmetic repository."""
    if name == "desk_project_files":
        return {"files": sorted(state["repo"])}
    if name == "desk_read_code":
        content = state["repo"].get(args["path"])
        return (
            {"path": args["path"], "content": content}
            if content is not None
            else {"error": "unknown path"}
        )
    if name == "desk_edit_code":
        p = args["path"]
        old = args["old"]
        new = args["new"]
        if (
            p != "src/tariff.py"
            or not old
            or len(new) > 1500
            or state["repo"][p].count(old) != 1
        ):
            return {"error": "select one unique span in src/tariff.py"}
        source = state["repo"][p].replace(old, new, 1)
        if len(source) > 1500:
            return {"error": "edit exceeds file size"}
        state["repo"][p] = source
        state["events"].append(["edit", p])
        return {"path": p, "updated": True}
    if name == "desk_run_tests":
        return run_suite(state["repo"]["src/tariff.py"], state["public_tests"])
    if name == "desk_search_web":
        words = set(re.findall(r"\w+", args["query"].casefold()))
        if not words:
            return {"error": "empty search"}

        def score(page):
            content = " ".join(
                [page["title"], page["publisher"], page["workspace"], page["scope"]]
            ).casefold()
            return len(words & set(re.findall(r"\w+", content)))

        matches = sorted(
            (p for p in state["pages"] if score(p)), key=lambda p: (-score(p), p["url"])
        )[:8]
        return {
            "results": [
                {
                    k: p[k]
                    for k in ("url", "title", "publisher", "date", "scope", "status")
                }
                for p in matches
            ]
        }
    if name == "desk_open_page":
        page = next((p for p in state["pages"] if p["url"] == args["url"]), None)
        return (
            copy.deepcopy(page)
            if page
            else {"error": "URL outside the frozen catalogue"}
        )
    return {"error": "unknown tool"}
