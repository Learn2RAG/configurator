import unittest
from typing import Any
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from ..app import add_session_middleware
from ..auth.oauth import build_router
from ...utils.user_auth_types import UserAuth
from ..constants import SESSION_USER_AUTHS

SHAREPOINT = {
    'loader_id': 'sp',
    'loader_type': 'SharepointLoader',
    'label': 'SharePoint',
    'user_auth_type': 'oauth',
    'client_id': 'sp_client',
    'client_secret': 'sp_secret',
    'tenant_id': 'example.onmicrosoft.com',
}


def _client() -> TestClient:
    app = FastAPI()
    add_session_middleware(app, 'test-key')

    def login_handler(request: Request, name: str, entry: UserAuth) -> None:
        request.session[SESSION_USER_AUTHS] = {name: entry}

    app.include_router(build_router({'loaders': [SHAREPOINT]}, login_handler, lambda request, name: None),
                       prefix='/auth/oauth')

    @app.get('/session-test')
    async def session_test(request: Request) -> dict[str, Any]:
        return dict(request.session)

    return TestClient(app)


class MicrosoftCallbackTestCase(unittest.TestCase):
    def test_session_contains_no_token(self) -> None:
        token = {
            'access_token': 'a' * 3000,
            'id_token': 'i' * 3000,
            'userinfo': {'oid': 'user-oid', 'exp': 1_800_000_000},
        }
        client = _client()
        with patch('authlib.integrations.starlette_client.StarletteOAuth2App.authorize_access_token',
                   AsyncMock(return_value=token)):
            response = client.get('/auth/oauth/callback?state=sp:abc&code=x', follow_redirects=False)
        self.assertIn(response.status_code, (302, 307))
        session = client.get('/session-test').json()
        self.assertEqual(session[SESSION_USER_AUTHS], {'sp': {'oid': 'user-oid', 'expires_at': 1_800_000_000}})

    def test_failed_login_is_logged_and_stays_logged_out(self) -> None:
        client = _client()
        with patch('authlib.integrations.starlette_client.StarletteOAuth2App.authorize_access_token',
                   AsyncMock(side_effect=RuntimeError('access_denied'))):
            with self.assertLogs('learn2rag.userui.auth.oauth', 'ERROR') as logs:
                response = client.get('/auth/oauth/callback?state=sp:abc&error=access_denied')
        self.assertEqual(response.status_code, 400)
        self.assertIn('access_denied', logs.output[0])
        self.assertNotIn(SESSION_USER_AUTHS, client.get('/session-test').json())
