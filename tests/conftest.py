"""Every test uses its own GenoLR home folder, so the user's bins library (and the built-in starter bins
copied into it) never influences a test, and tests never write into it."""
import os
import tempfile

import pytest


@pytest.fixture(autouse=True)
def _isolated_genolr_home(monkeypatch):
    d = tempfile.mkdtemp(prefix="genolr_test_home_")
    monkeypatch.setenv("GENOLR_HOME", d)
    monkeypatch.setenv("GENOLR_NO_BUILTIN_BINS", "1")
    from genolr import binlib
    monkeypatch.setattr(binlib, "_seeded", False)
    yield
