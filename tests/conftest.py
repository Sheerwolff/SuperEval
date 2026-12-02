"""Tests always run against a throwaway SQLite database, never the DATABASE_URL in .env (which may be the
production Neon database). Set before any app module loads settings; load_dotenv never overrides it."""
import os
import tempfile
from pathlib import Path

os.environ["DATABASE_URL"] = f"sqlite:///{(Path(tempfile.mkdtemp(prefix='supereval-tests-')) / 'test.db').as_posix()}"
# no snapshot downloads from tests (the API would otherwise fetch the published snapshot at startup)
os.environ["SNAPSHOT_REPO"] = ""
os.environ["SNAPSHOT_REFRESH_MINUTES"] = "0"

import pytest  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def golden_set():
    """The committed golden set, as on a freshly deployed app (CI starts from the same empty database)."""
    from app.evals import golden

    golden.import_file()
