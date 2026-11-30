"""Check source provenance and controlled-ablation boundaries."""

import base64
import hashlib
import io
import json
from copy import deepcopy
from zipfile import ZipFile

import pytest

from scripts.ablation_report import REQUIRED_SOURCES, inspect_source, validate_cohort


def bundle(variant="full"):
    """Create a minimal archived submission with a valid internal notebook."""
    cells = {"cells": [{"cell_type": "code", "source": ["y = 1"]}]}
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        for path in REQUIRED_SOURCES:
            archive.writestr(
                path, json.dumps(cells) if path.endswith(".ipynb") else "y = 1"
            )
    raw = buffer.getvalue()
    code = (
        f"VARIANT = {variant!r}\nARCHIVE = {base64.b64encode(raw).decode()!r}\n"
        f"DIGEST = {hashlib.sha256(raw).hexdigest()!r}\nEPOCHS = 3\n"
    )
    return {"cells": [{}, {"source": code}]}, cells


def test_archive_rejects_mismatched_executed_cells():
    source, executed = bundle()
    assert inspect_source(source, executed)["settings"] == {
        "VARIANT": "full",
        "EPOCHS": 3,
    }
    executed["cells"][0]["source"] = "y = 2"
    with pytest.raises(ValueError, match="executed code"):
        inspect_source(source, executed)


def test_cohort_allows_historical_source_drift_and_rejects_unmatched_removals():
    source, _ = bundle()
    baseline = {
        "schedule": {"epochs": 3},
        "data_sha256": {},
        "split_counts": {"test": 492},
        "runtime": {},
        "encoder": {"variant": "full"},
        "proxy": {m: {"data_sha256": "x"} for m in ("once", "repeat")},
        "source": inspect_source(source),
    }
    different = deepcopy(baseline)
    different["source"]["bundle_sha256"] = "historical"
    validate_cohort({"matched_reference": baseline, "full": different})
    with pytest.raises(ValueError, match="Source or wrapper differs"):
        validate_cohort({"matched_reference": baseline, "parallel": different})
    different = deepcopy(baseline)
    different["schedule"]["epochs"] = 2
    with pytest.raises(ValueError, match="schedule"):
        validate_cohort({"matched_reference": baseline, "without_cf": different})
