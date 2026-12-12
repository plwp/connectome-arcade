from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def data_root_in_tmp(monkeypatch, tmp_path):
    """No test may touch the real downloaded data."""
    monkeypatch.setenv("DIVES_DATA", str(tmp_path / "data"))
