import pytest
from fastapi.testclient import TestClient

from ai_api.main import create_app
from ai_api.ratelimit import limiter
from ai_api.settings import ApiSettings

CLIENT, ADMIN = "client-key-" + "c" * 20, "admin-key-" + "a" * 20


@pytest.fixture
def client(tmp_path):
    limiter.__init__() if hasattr(limiter, "__init__") else None
    s = ApiSettings(env="development", data_dir=str(tmp_path), ai_api_keys=CLIENT, ai_api_admin_keys=ADMIN, log_json=False)
    with TestClient(create_app(s)) as c:
        yield c


H_CLIENT, H_ADMIN = {"X-API-Key": CLIENT}, {"X-API-Key": ADMIN}
