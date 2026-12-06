"""Resolve the core package for Uvicorn without an editable install."""

import os
import sys
from pathlib import Path

AICORE_DIR = os.getenv("AICORE_DIR", str(Path(__file__).resolve().parents[2]))
_SOURCE_DIR = str(Path(AICORE_DIR).resolve() / "src")
if _SOURCE_DIR not in sys.path:
    sys.path.insert(0, _SOURCE_DIR)
