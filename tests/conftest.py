"""
Спільна ізоляція бази й файлових артефактів та вимкнення зовнішньої телеметрії тестів.
"""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["CREWAI_TESTING"] = "true"


@pytest.fixture(autouse=True)
def review_database(tmp_path, monkeypatch):
    from backend import database

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(database, "REVIEW_DB", tmp_path / "reviews.db")
