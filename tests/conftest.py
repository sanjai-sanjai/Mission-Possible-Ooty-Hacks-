"""Test configuration: an isolated temporary database for every test session; models and data are read from the
real store (read-only) and tests that need them are skipped with the reason when they are not trained yet.
Synthetic arrays appear only in unit tests of algorithms, never as model results."""
import os
import sys
import tempfile
from pathlib import Path

_tmp = Path(tempfile.mkdtemp(prefix="echoes-test-"))
os.environ["ECHOES_DATABASE_URL"] = f"sqlite:///{(_tmp / 'test.db').as_posix()}"
os.environ["ECHOES_WARMUP"] = "0"
os.environ["ECHOES_JOBS_DISABLED"] = "1"
os.environ["ECHOES_RESEARCHER_KEY"] = "test-researcher-key-0123456789"
os.environ["ECHOES_ADMIN_KEY"] = "test-admin-key-0123456789abcdef"
os.environ.setdefault("ECHOES_PUBLIC_READ", "1")
os.environ["ECHOES_OPEN_ACCESS"] = "0"  # the tests check the key roles
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from echoes.services.power import full_speed  # noqa: E402

full_speed()  # Windows slows windowless programs on battery, and the tests are one

RESEARCHER = {"X-API-Key": os.environ["ECHOES_RESEARCHER_KEY"]}
ADMIN = {"X-API-Key": os.environ["ECHOES_ADMIN_KEY"]}


@pytest.fixture(scope="session")
def tmpdir_session():
    return _tmp


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from echoes.api.app import app

    with TestClient(app) as c:
        yield c


def champion(name):
    from echoes.ml import registry

    return registry.champion(name)


needs_models = pytest.mark.skipif(not all(champion(n) for n in ("vision-species", "audio-species", "novelty")),
                                  reason="trained models are not registered yet (run the training stages)")


@pytest.fixture(autouse=True)
def fresh_limits():
    """The upload limit counts per minute, so the uploads of one test must not use up the limit of the next one."""
    from echoes.api.security import limiter

    limiter.b.clear()
