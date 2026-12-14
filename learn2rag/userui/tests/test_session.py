import base64
import json
import unittest
from typing import Any
from unittest.mock import patch

import itsdangerous
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from ..app import SESSION_SECRET_ENV, add_session_middleware, session_secret_key
from ..constants import SESSION_USER_AUTHS


def _session_cookie(data: dict[str, Any], secret: str) -> str:
    # Same format as starlette.middleware.sessions.SessionMiddleware
    payload = base64.b64encode(json.dumps(data).encode())
    return itsdangerous.TimestampSigner(secret).sign(payload).decode()


def _client(secret: str) -> TestClient:
    app = FastAPI()
    add_session_middleware(app, secret)

    @app.get('/session-test')
    async def session_test(request: Request) -> dict[str, Any]:
        return dict(request.session.get(SESSION_USER_AUTHS, {}))

    return TestClient(app)


class SessionSecretTestCase(unittest.TestCase):
    def test_cookie_signed_with_the_key_is_accepted(self) -> None:
        client = _client('right-key')
        client.cookies.set('session', _session_cookie({SESSION_USER_AUTHS: {'sp': {'oid': 'u'}}}, 'right-key'))
        self.assertEqual(client.get('/session-test').json(), {'sp': {'oid': 'u'}})

    def test_cookie_signed_with_another_key_is_ignored(self) -> None:
        client = _client('right-key')
        client.cookies.set('session', _session_cookie({SESSION_USER_AUTHS: {'sp': {'oid': 'other'}}}, 'FIXME'))
        self.assertEqual(client.get('/session-test').json(), {})

    def test_key_from_environment(self) -> None:
        with patch.dict('os.environ', {SESSION_SECRET_ENV: 'from-env'}):
            self.assertEqual(session_secret_key(), 'from-env')
            self.assertEqual(session_secret_key('configured'), 'configured')

    def test_random_key_without_configuration(self) -> None:
        with patch.dict('os.environ', {SESSION_SECRET_ENV: ''}):
            with self.assertLogs('learn2rag.userui.app', 'WARNING'):
                first = session_secret_key()
            with self.assertLogs('learn2rag.userui.app', 'WARNING'):
                second = session_secret_key()
        self.assertNotEqual(first, second)
        self.assertGreaterEqual(len(first), 32)
