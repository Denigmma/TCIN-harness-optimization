"""Read-only evidence tools for supplied text, simple CSV ledgers and local guides."""

from __future__ import annotations

import csv
import io
import re
from decimal import Decimal, InvalidOperation, localcontext

GUIDE = {
    "pilot": "A participant can continue a saved conversation with the same settings and compare two replies.",
    "documents": "Reference a document identifier and numbered line when citing a passage.",
    "tables": "Upload a delimited UTF-8 table with one header row. Aggregate matching rows by an exact field value.",
    "service": "Quoted prices exclude the service fee. Verify availability and restrictions before reserving an offer.",
}
PARAMS = {
    "list_documents": (
        "List documents attached to the current participant conversation.",
        {},
    ),
    "find_passages": (
        "Search supplied documents for evidence and return numbered lines.",
        {"query": "string"},
    ),
    "aggregate_table": (
        "Aggregate a numeric CSV column after filtering an exact category. Use empty filter fields for all rows.",
        {
            "document": "string",
            "column": "string",
            "operation": ["sum", "mean", "min", "max", "count"],
            "filter_column": "string",
            "filter_value": "string",
        },
    ),
    "calculate": (
        "Compute a decimal arithmetic operation on two numbers.",
        {
            "operation": ["add", "subtract", "multiply", "divide"],
            "left": "string",
            "right": "string",
        },
    ),
    "search_local_guide": (
        "Look up operating instructions in the local pilot reference guide.",
        {"query": "string"},
    ),
}


def schemas():
    """Expose input types and explicit enums, without hidden service state."""
    items = []
    for name, (description, fields) in PARAMS.items():
        props = {
            k: {"type": "string", "enum": v} if isinstance(v, list) else {"type": v}
            for k, v in fields.items()
        }
        items.append(
            {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": props,
                    "required": list(props),
                    "additionalProperties": False,
                },
            }
        )
    return items


def attach(state, attachments):
    """Preserve every validated text attachment from this arm's participant turns."""
    store = state.setdefault("documents", {})
    for item in attachments:
        if isinstance(item.get("text"), str):
            doc_id = f"D{len(store) + 1}"
            store[doc_id] = {
                "name": str(item.get("name", doc_id)),
                "text": item["text"],
            }


def words(text):
    """Extract comparable Unicode word stems without executing the query."""
    return set(re.findall(r"[^\W_]+", text.casefold()))


def passages(docs, query):
    """Rank matching lines by term overlap and return bounded excerpts."""
    terms = words(query)
    hits = []
    for key, item in docs.items():
        for line, passage in enumerate(item["text"].splitlines(), start=1):
            score = len(terms & words(passage))
            if score:
                hits.append((score, key, line, passage.strip()[:900]))
    hits.sort(key=lambda row: (-row[0], row[1], row[2]))
    return [{"document": k, "line": n, "text": t} for _, k, n, t in hits[:5]]


def number(raw):
    """Accept bounded finite conventional decimals only."""
    if not re.fullmatch(r"[+-]?\d{1,20}(\.\d{1,10})?", raw.strip()):
        raise ValueError(
            "Expected a decimal number with at most twenty integral digits"
        )
    return Decimal(raw)


def formatted(value):
    """Render numeric tool outputs without machine-dependent binary rounding."""
    return format(value.normalize(), "f")


def aggregate(documents, args):
    """Calculate the requested metric over all matching rows of a delimited file."""
    item = documents.get(args["document"])
    if not item:
        return {"error": "unknown document"}
    text = item["text"]
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t")
    except csv.Error:
        return {"error": "document is not a supported delimited table"}
    rows = csv.DictReader(io.StringIO(text), dialect=dialect)
    fields = rows.fieldnames or []
    if args["column"] not in fields or (
        args["filter_column"] and args["filter_column"] not in fields
    ):
        return {"error": "unknown column", "columns": fields[:64]}
    selected = [
        row
        for row in rows
        if not args["filter_column"]
        or row[args["filter_column"]] == args["filter_value"]
    ]
    op = args["operation"]
    if op == "count":
        value = Decimal(len(selected))
    elif selected:
        values = [number(str(row[args["column"]])) for row in selected]
        if op == "sum":
            value = sum(values)
        elif op == "mean":
            value = sum(values) / len(values)
        else:
            value = (min if op == "min" else max)(values)
    else:
        return {"error": "no matching rows"}
    return {
        "document": args["document"],
        "value": formatted(value),
        "rows": len(selected),
    }


def execute(state, name, args):
    """Dispatch finite read-only operations on the arm's stored documents."""
    if name not in PARAMS:
        return {"error": "unknown document tool"}
    fields = PARAMS[name][1]
    if not isinstance(args, dict) or set(args) != set(fields):
        return {"error": "invalid arguments", "required": list(fields)}
    if any(not isinstance(v, str) or len(v) > 2048 for v in args.values()):
        return {"error": "expected bounded strings"}
    if any(
        isinstance(spec, list) and args[k] not in spec for k, spec in fields.items()
    ):
        return {"error": "unknown operation"}
    docs = state.get("documents", {})
    if name == "list_documents":
        return {
            "documents": [
                {"id": k, "name": v["name"], "characters": len(v["text"])}
                for k, v in docs.items()
            ]
        }
    if name == "find_passages":
        return {"matches": passages(docs, args["query"])}
    if name == "search_local_guide":
        guide_docs = {k: {"text": v} for k, v in GUIDE.items()}
        return {"matches": passages(guide_docs, args["query"])}
    try:
        with localcontext() as precision:
            precision.prec = 60
            if name == "aggregate_table":
                return aggregate(docs, args)
            a, b = number(args["left"]), number(args["right"])
            match args["operation"]:
                case "add":
                    value = a + b
                case "subtract":
                    value = a - b
                case "multiply":
                    value = a * b
                case "divide":
                    if b == 0:
                        return {"error": "division by zero"}
                    value = a / b
            return {"value": formatted(value)}
    except (InvalidOperation, ValueError, csv.Error):
        return {"error": "could not parse the supplied numeric data"}
