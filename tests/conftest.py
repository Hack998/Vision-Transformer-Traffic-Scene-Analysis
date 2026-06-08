"""Test suite configuration — loaded automatically by pytest before any test runs.

Adds the project root directory to the Python import path so that
``import src`` works correctly regardless of which directory pytest is
launched from.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
