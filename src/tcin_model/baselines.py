"""Evaluate fixed decisions and per-catalogue lexical retrieval on existing splits."""

import argparse
import math
import re
from collections import Counter
from pathlib import Path

from .data import NO_TOOL, STRATEGIES, describe_tools, load_records
from .report import descending, observation, write_reports

_WORDS = re.compile(r"[^\W_]+", re.UNICODE)
_STOPS = frozenset(
    [
        "a",
        "an",
        "the",
        "is",
        "am",
        "are",
        "in",
        "of",
        "to",
        "if",
        "for",
        "and",
        "with",
        "be",
        "or",
        "that",
        "it",
        "by",
        "on",
        "as",
        "from",
        "whether",
        "object",
        "string",
        "type",
        "required",
        "properties",
        "description",
        "parameters",
    ]
)


def tokens(text):
    """Tokenize names and schema fields on punctuation, whitespace and underscores."""
    return [t for t in _WORDS.findall(text.casefold()) if t not in _STOPS]


def lexical(record):
    """Score schema documents with BM25 and always propose GATHER."""
    names, documents = describe_tools(record)
    terms = set(tokens(record["context"]))
    bag = [Counter(tokens(doc)) for doc in documents]
    lengths = [sum(doc.values()) for doc in bag]
    n = len(documents)
    average = sum(lengths) / n if n else 1
    scores = {}
    for name, length, counts in zip(names, lengths, bag):
        score = 0.0
        for term in sorted(terms & counts.keys()):
            df = sum(term in doc for doc in bag)
            idf = math.log1p((n - df + 0.5) / (df + 0.5))
            normalizer = 1.2 * (0.25 + 0.75 * length / (average or 1))
            score += idf * counts[term] * 2.2 / (counts[term] + normalizer)
        scores[name] = score
    scores[NO_TOOL] = 0.0 if any(scores.values()) else 1.0
    return {
        "strategy": "GATHER",
        "tool": descending(scores)[0],
        "intervene": True,
        "tools": dict.fromkeys(STRATEGIES, scores),
    }


def fixed(record):
    """Always recommend CONTINUE with NO_TOOL and order remaining names alphabetically."""
    names, _ = describe_tools(record)
    scores = {name: float(name == NO_TOOL) for name in names}
    return {
        "strategy": "CONTINUE",
        "tool": NO_TOOL,
        "intervene": True,
        "tools": dict.fromkeys(STRATEGIES, scores),
    }


def silence(_record):
    """Emit no message and assign the experimental no-feedback control to each state."""
    return {"strategy": None, "tool": None, "intervene": False}


def main():
    """Run the three zero-fit methods and output matching reports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    args = parser.parse_args()
    records, hashes = load_records(args.data)
    for method in (silence, fixed, lexical):
        rows = [observation(r, method(r)) for r in records[args.split]]
        meta = {"method": method.__name__, "split": args.split, "data_sha256": hashes}
        result = write_reports(args.output / args.split / method.__name__, rows, meta)
        print(method.__name__, result["overall"])


if __name__ == "__main__":
    main()
