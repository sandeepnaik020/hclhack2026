import shutil
import tempfile
from pathlib import Path

import pytest

from app import config

ORIGINAL_DB = config.DB_PATH


@pytest.fixture(scope="module")
def temp_db():
    """Each test module works on its own copy of the database; the real one is never changed."""
    tmp = Path(tempfile.mkdtemp())
    shutil.copy(ORIGINAL_DB, tmp / "test.db")
    config.DB_PATH = tmp / "test.db"
    yield config.DB_PATH
    config.DB_PATH = ORIGINAL_DB
    shutil.rmtree(tmp, ignore_errors=True)
