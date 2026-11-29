"""Load only service-specific local settings while respecting exported overrides."""

import os
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]


def configure(keys, path=None):
    """Import the selected dotenv entries into the current CLI process."""
    values = dotenv_values(path or ROOT / ".env", interpolate=False)
    for key in keys:
        if key not in os.environ and values.get(key):
            os.environ[key] = values[key]
