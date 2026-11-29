"""Pytest configuration ensuring clean in-memory session state per test."""

import sys
from pathlib import Path

import pytest

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.session_store import session_store


@pytest.fixture(autouse=True)
def reset_default_session():
    """Clear the default in-memory session before and after every test."""
    session_store.stop_and_clear("default")
    yield
    session_store.stop_and_clear("default")
