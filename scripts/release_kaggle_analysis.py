"""Validate the public analysis and optionally add it to the checked run staging tree.

Default execution is read-only. Use --stage after reviewing the printed inventory.
Run the Kaggle CLI separately after confirming the preceding published version.
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from release_kaggle_runs import DEST, ROOT, check

SOURCE = ROOT / "docs/analysis"
TARGET = DEST / "docs/analysis"
REPO = "https://github.com/Denigmma/TCIN-harness-optimization"
LINK = re.compile(r"(\]\()([^)]*)(\))")
INTRO = """# Results and verification

Read **docs/analysis/REPORT.md** for the Russian research report. The adjacent
figures, annotations and tables contain the evidence behind the comparisons.
**docs/analysis/README.md** explains how to reproduce the measurements from the
published files. Read the panel definition before comparing scores. The original
attempts and the analysis with selected completed retries remain distinguishable.
The **runs/** snapshot is unchanged from the compact release.

[Rendered report and figures](https://github.com/Denigmma/TCIN-harness-optimization/blob/main/docs/analysis/REPORT.md)

"""


def rewrite(path, match):
    """Keep local links intact and point external repository links to GitHub."""
    _, url, _ = match.groups()
    if url.startswith(("https://", "#")):
        return match.group()
    local, sep, fragment = url.partition("#")
    dest = (path.parent / local).resolve()
    if not dest.exists() or not dest.is_relative_to(ROOT):
        raise ValueError(f"Unresolved link in {path.name}: {url}")
    if dest.is_relative_to(SOURCE):
        return match.group()
    kind = "tree" if dest.is_dir() else "blob"
    return f"]({REPO}/{kind}/main/{dest.relative_to(ROOT)}{sep}{fragment})"


def collect():
    """Limit the publication to public documentation, tables and figures."""
    files = {}
    for p in sorted(SOURCE.rglob("*")):
        if p.is_symlink() or not p.resolve().is_relative_to(SOURCE):
            raise ValueError(f"External analysis path: {p}")
        if p.is_dir():
            continue
        rel = p.relative_to(SOURCE)
        if p.suffix not in {".md", ".csv", ".pdf", ".png"}:
            raise ValueError(f"Unexpected analysis artifact: {rel}")
        if p.suffix in {".pdf", ".png"}:
            if rel.parts[0] != "figures":
                raise ValueError(f"Unexpected binary outside figures: {rel}")
            content = p.read_bytes()
            if not content.startswith((b"%PDF-", b"\x89PNG\r\n\x1a\n")):
                raise ValueError(f"Invalid image: {rel}")
            if any(
                part in content
                for part in (
                    b"/Users/",
                    b"/private/",
                    b"sk-or-",
                    b"KGAT_",
                    b"/JavaScript",
                )
            ):
                raise ValueError(f"Review figure metadata: {rel}")
        else:
            text = p.read_text()
            if p.suffix == ".md":
                text = LINK.sub(lambda m, source=p: rewrite(source, m), text)
            check(text.replace("denismuradyan", "public-kaggle-owner"), rel)
            content = text.encode()
        files[rel] = content
    required = {Path("REPORT.md"), Path("README.md"), Path("annotations/RUBRIC.md")}
    if not required.issubset(files):
        raise ValueError(f"Missing documentation: {required - files.keys()}")
    return files


def stage(files):
    """Append a directory without mutating the previous experimental snapshot."""
    if TARGET.exists():
        raise FileExistsError(TARGET)
    for name, content in files.items():
        dest = TARGET / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
    manifest = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in files.items()
    )
    (TARGET / "SHA256SUMS").write_text(manifest)
    path = DEST / "dataset-metadata.json"
    card = json.loads(path.read_text())
    card["subtitle"] = (
        "TCIN training data, 11,520 agent episodes, traces and paired analysis"
    )
    if not card["description"].startswith(INTRO):
        card["description"] = INTRO + card["description"]
    path.write_text(json.dumps(card, indent=2) + "\n")


def main():
    """Inspect candidate files or stage them after the run release is verified."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        action="store_true",
        help="Copy the reviewed analysis into the Kaggle staging tree.",
    )
    args = parser.parse_args()
    files = collect()
    print(Counter(p.suffix for p in files))
    print(sum(map(len, files.values())), "bytes")
    if args.stage:
        stage(files)


if __name__ == "__main__":
    main()
