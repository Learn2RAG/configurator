import base64
import binascii
from secrets import compare_digest
from typing import (
    Any,
    Awaitable,
    Callable,
    MutableMapping,
)

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import PlainTextResponse, Response
from starlette.types import ASGIApp, Receive, Scope, Send


class PrefixRewriteMiddleware(BaseHTTPMiddleware):
    def __init__(
            self,
            app: Callable[[MutableMapping[str, Any], Callable[[], Awaitable[MutableMapping[str, Any]]], Callable[[MutableMapping[str, Any]], Awaitable[None]]], Awaitable[None]],
            *,
            source: str,
            target: str,
            paths: list[str],
    ):
        super().__init__(app)
        self.src = source
        self.dst = target
        self.paths = paths

    async def dispatch(self, req: Request, call_next: RequestResponseEndpoint) -> Response:
        path = req.url.path
        if path.startswith(self.src):
            if any(path.startswith(self.src + item) for item in self.paths):
                req.scope['path'] = path.replace(self.src, self.dst, 1)
        return await call_next(req)


def basic_auth_matches(authorization: str | None, username: str, password: str) -> bool:
    """Whether an `Authorization: Basic ...` header carries these credentials."""
    if not authorization:
        return False
    scheme, _, encoded = authorization.partition(' ')
    if scheme.lower() != 'basic':
        return False
    try:
        decoded = base64.b64decode(encoded.strip(), validate=True).decode('utf-8')
    except (binascii.Error, UnicodeDecodeError):
        return False
    given_username, separator, given_password = decoded.partition(':')
    # Compare both, so the time taken does not tell which one was wrong
    username_ok = compare_digest(given_username.encode('utf-8'), username.encode('utf-8'))
    password_ok = compare_digest(given_password.encode('utf-8'), password.encode('utf-8'))
    return bool(separator) and username_ok and password_ok


class BasicAuthMiddleware:
    """Require HTTP basic auth for every request, including apps attached with `mount()`.

    FastAPI's app-level `dependencies` only apply to the app's own routes, not to mounted
    apps, so the check has to happen here, before routing.
    """

    def __init__(self, app: ASGIApp, *, username: str, password: str, public_paths: frozenset[str] = frozenset(), realm: str = 'Learn2RAG') -> None:
        self.app = app
        self.username = username
        self.password = password
        self.public_paths = public_paths
        self.realm = realm

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope['type'] not in ('http', 'websocket') or scope['path'] in self.public_paths:
            await self.app(scope, receive, send)
            return
        authorization = None
        for name, value in scope.get('headers', []):
            if name == b'authorization':
                authorization = value.decode('latin-1')
                break
        if basic_auth_matches(authorization, self.username, self.password):
            await self.app(scope, receive, send)
            return
        if scope['type'] == 'websocket':
            # Refuse the handshake; a websocket cannot answer with a 401 page
            await send({'type': 'websocket.close', 'code': 1008})
            return
        response = PlainTextResponse(
            'login required',
            status_code=401,
            headers={'WWW-Authenticate': f'Basic realm="{self.realm}"'},
        )
        await response(scope, receive, send)
