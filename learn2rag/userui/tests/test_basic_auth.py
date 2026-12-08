import base64
import os
import stat
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from learn2rag.userui import load_session_secret
from learn2rag.userui.app import HEALTH_PATH, build_app
from learn2rag.utils.starlette import basic_auth_matches

USERNAME = 'chat'
PASSWORD = 'secret:with:colons'

# Everything that reaches documents or the LLM, including the mounted /api and /chat apps
PROTECTED = [
    ('GET', '/'),
    ('GET', '/test'),
    ('GET', '/chat/'),
    ('GET', '/chat/v1/models'),
    ('GET', '/api/v1/models'),
    ('POST', '/api/v1/chat/completions'),
    ('POST', '/chat/v1/chat/completions'),
    ('GET', '/auth/oauth/'),
]


def basic(username: str, password: str) -> str:
    return 'Basic ' + base64.b64encode(f'{username}:{password}'.encode()).decode()


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv('LEARN2RAG_PATH', str(tmp_path))
    # raise_server_exceptions=False: without Qdrant or an LLM the API answers 500, which still proves it was reached
    return TestClient(build_app(basic_username=USERNAME, basic_password=PASSWORD), raise_server_exceptions=False)


def request(client: TestClient, method: str, path: str, headers: dict[str, str]) -> int:
    json = {'model': 'learn2rag', 'messages': [{'role': 'user', 'content': 'hi'}]} if method == 'POST' else None
    return int(client.request(method, path, json=json, headers=headers).status_code)


@pytest.mark.parametrize(('method', 'path'), PROTECTED)
def test_requires_login(client: TestClient, method: str, path: str) -> None:
    response = client.request(method, path)
    assert response.status_code == 401
    assert response.headers['WWW-Authenticate'].startswith('Basic')


@pytest.mark.parametrize(('method', 'path'), PROTECTED)
def test_rejects_wrong_password(client: TestClient, method: str, path: str) -> None:
    assert request(client, method, path, headers={'Authorization': basic(USERNAME, 'wrong')}) == 401


@pytest.mark.parametrize(('method', 'path'), PROTECTED)
def test_accepts_login(client: TestClient, method: str, path: str) -> None:
    assert request(client, method, path, headers={'Authorization': basic(USERNAME, PASSWORD)}) != 401


def test_health_needs_no_login(client: TestClient) -> None:
    response = client.get(HEALTH_PATH)
    assert response.status_code == 200
    assert response.json() == {'message': 'ok'}


def test_open_without_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('LEARN2RAG_PATH', str(tmp_path))
    client = TestClient(build_app())
    assert client.get('/').status_code == 200


@pytest.mark.parametrize(('header', 'expected'), [
    (basic(USERNAME, PASSWORD), True),
    (basic(USERNAME, PASSWORD).replace('Basic', 'basic'), True),
    (basic(USERNAME, 'secret'), False),
    (basic('other', PASSWORD), False),
    (basic('', ''), False),
    ('Basic ' + base64.b64encode(USERNAME.encode()).decode(), False),  # no ':'
    ('Basic not-base64!', False),
    ('Bearer ' + base64.b64encode(f'{USERNAME}:{PASSWORD}'.encode()).decode(), False),
    ('', False),
    (None, False),
])
def test_basic_auth_matches(header: str | None, expected: bool) -> None:
    assert basic_auth_matches(header, USERNAME, PASSWORD) is expected


def test_session_secret_is_created_once(tmp_path: Path) -> None:
    path = tmp_path / 'session_secret'
    secret = load_session_secret(path)
    assert secret and len(secret) >= 32
    assert load_session_secret(path) == secret, 'kept across restarts'
    if os.name == 'posix':
        assert stat.S_IMODE(path.stat().st_mode) == 0o600, 'only readable by its owner'


def test_session_secret_without_file() -> None:
    assert load_session_secret(None) is None
