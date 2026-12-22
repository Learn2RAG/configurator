"""Start the chat from pipeline.yml with CHAT credentials, as an internet-facing install would."""
import base64
import json
import shutil
import socket
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from ..compose import Project
from ..utils import is_windows, save_data_path, waitUntil

template_dir = Path(__file__).resolve().parent.parent / 'ui' / 'templates' / 'compose' / 'pipelines'
data_dir = Path(__file__).resolve().parent / 'data'
# Built by services/install-llamacpp, not in CI: the chat then leaves /chat/ unmounted
chat_ui_built = (Path(__file__).resolve().parent.parent.parent / 'services' / 'llama.cpp' / 'tools' / 'ui' / 'dist').is_dir()

PROJECT_NAME = 'test'


def free_port() -> int:
    # Not 5002 like the other pipeline tests: a chat they just stopped may still hold it
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return int(s.getsockname()[1])


PORT = free_port()
BASE_URL = f'http://localhost:{PORT}'
USERNAME = 'chat'
PASSWORD = 'chat-password'


def status(path: str, *, login: tuple[str, str] | None = None, body: dict[str, Any] | None = None) -> int:
    headers = {'Content-Type': 'application/json'}
    if login:
        headers['Authorization'] = 'Basic ' + base64.b64encode(':'.join(login).encode()).decode()
    data = json.dumps(body).encode() if body is not None else None
    try:
        with urllib.request.urlopen(urllib.request.Request(BASE_URL + path, data=data, headers=headers), timeout=60) as response:
            return int(response.status)
    except urllib.error.HTTPError as e:
        return e.code


def remove_project() -> None:
    if project := Project.get(PROJECT_NAME):
        if project.running:
            project.stop()
        project.remove()


@pytest.fixture
def chat() -> Iterator[Project]:
    storage_path = Path(save_data_path('Learn2RAG', 'tests'))
    remove_project()
    shutil.rmtree(storage_path, ignore_errors=True)
    storage_path.mkdir(parents=True, exist_ok=True)
    import_config = {'loaders': [{'loader_id': 'local_test', 'loader_type': 'DirectoryLoader', 'recursive': 'True', 'path': str(data_dir)}]}
    # pipeline.yml expects importer_config.json to be written by a previous import
    (storage_path / 'importer_config.json').write_text(json.dumps(import_config), encoding='utf-8')
    template_context = {
        'is_windows': is_windows(),
        'learn2rag_scheme': 'http',
        'learn2rag_hostname': 'localhost',
        'learn2rag_path': Path(__file__).resolve().parent.parent.parent,
        'config': {'CHAT': {'username': USERNAME, 'password': PASSWORD}},
        'storage_path': storage_path,
        'ports': {'pipeline': PORT},
        'qdrant_api_key': '',
        'language_model': {'api': 'ChatFake'},
        'pipeline': {'qdrant_path': storage_path / 'qdrant_persistence'},
        'import_config': import_config,
    }
    project = Project.create(template_dir / 'pipeline.yml', PROJECT_NAME, template=True, template_context=template_context)
    assert project is not None
    project.start()
    try:
        yield project
    finally:
        remove_project()
        shutil.rmtree(storage_path, ignore_errors=True)


def test_chat_requires_login(chat: Project) -> None:
    def healthy() -> None:
        project = Project.get(PROJECT_NAME)
        assert project is not None and project.running
        # The admin UI only offers "open chat" for a healthy pipeline
        assert project.health, 'healthcheck passes although the chat needs a login'
    waitUntil(healthy, timeout=120 * 1000)

    question: dict[str, Any] = {'model': 'learn2rag', 'messages': [{'role': 'user', 'content': 'What are rabbits?'}]}
    for path in ['/', '/chat/', '/api/v1/models']:
        assert status(path) == 401, f'{path} needs a login'
        assert status(path, login=(USERNAME, 'wrong')) == 401, f'{path} rejects a wrong password'
        expected = 404 if path == '/chat/' and not chat_ui_built else 200
        assert status(path, login=(USERNAME, PASSWORD)) == expected, f'{path} works with the login'
    assert status('/api/v1/chat/completions', body=question) == 401, 'cannot ask without a login'
    assert status('/api/v1/chat/completions', login=(USERNAME, PASSWORD), body=question) == 200, 'can ask with the login'
