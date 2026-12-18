from pathlib import Path
from typing import Any
import logging
import os
import secrets

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from starlette.middleware.sessions import SessionMiddleware

from . import auth, chat
from .ai_notice import ai_notice, login_notice, select_language
from .constants import SESSION_USER_AUTHS
from ..bootstrap import setup_fastapi as learn2rag_bootstrap_setup
from ..pipeline import api
from ..pipeline.config import importer_config
from ..utils.starlette import BasicAuthMiddleware, PrefixRewriteMiddleware
from ..utils.user_auth import is_logged_in, seconds_until_expiry
from ..utils.user_auth_types import UserAuth

# Answers without login, so the pipeline's healthcheck works when basic auth is on
HEALTH_PATH = '/health'

SESSION_SECRET_ENV = 'USERUI_SESSION_SECRET'

logger = logging.getLogger(__name__)


def session_secret_key(configured: str | None = None) -> str:
    """Return the key that signs the session cookie.

    It comes from ``configured`` or the environment variable ``USERUI_SESSION_SECRET``. Without one, a random
    key is generated, so users have to log in again after a restart.
    """
    key = configured or os.environ.get(SESSION_SECRET_ENV)
    if key:
        return key
    logger.warning('No session secret configured (%s), using a random key: logins do not survive a restart',
                   SESSION_SECRET_ENV)
    return secrets.token_urlsafe(32)


def add_session_middleware(app: FastAPI, session_secret: str | None = None) -> None:
    """Add the session, required by the OAuth library; the signature makes the logins in it unforgeable."""
    app.add_middleware(SessionMiddleware, secret_key=session_secret_key(session_secret))


class TestResponse(BaseModel):
    message: str


def build_app(
        *,
        basic_username: str = '',
        basic_password: str = '',
        brand_text: str | None = None,
        session_secret: str | None = None,
) -> FastAPI:
    app = FastAPI()

    add_session_middleware(app, session_secret)

    auth_prefix = '/auth'
    # Always reassign the top-level key: Starlette only re-sends the session cookie
    # when a top-level key changes, so mutating the nested dict would be lost.
    def login_handler(request: Request, name: str, entry: UserAuth) -> None:
        user_auths = dict(request.session.get(SESSION_USER_AUTHS, {}))
        user_auths[name] = entry
        request.session[SESSION_USER_AUTHS] = user_auths
    def logout_handler(request: Request, name: str) -> None:
        user_auths = dict(request.session.get(SESSION_USER_AUTHS, {}))
        user_auths.pop(name, None)
        request.session[SESSION_USER_AUTHS] = user_auths
    auth_router = auth.build_router(importer_config, login_handler, logout_handler)
    app.include_router(
        auth_router,
        prefix=auth_prefix,
    )

    api_prefix = '/api'
    app.mount(api_prefix, api.build_app())

    chat_prefix = '/chat'
    # llama.cpp UI always uses a relative path
    app.add_middleware(
        PrefixRewriteMiddleware,
        source=chat_prefix,
        target=api_prefix,
        paths=[
            '/v1/models',
            '/v1/chat/completions',
        ],
       )
    try:
        app.mount(chat_prefix, chat.build_app())
    except RuntimeError:
        # "Directory '.../services/llama.cpp/tools/ui/dist' does not exist"
        if 'PYTEST_CURRENT_TEST' not in os.environ:
            raise

    templates = Jinja2Templates(directory=learn2rag_bootstrap_setup(app, [
        Path(__file__).parent.parent / 'userui' / 'templates',
    ]))

    @app.get('/')
    async def index(request: Request) -> HTMLResponse:
        language = select_language(request.headers.get('accept-language'))
        return templates.TemplateResponse(request, 'index.html', context={
            'html_lang': language,
            'ai_notice': ai_notice(language),
            'login_notice': login_notice(language),
            'is_logged_in': is_logged_in,
            'seconds_until_expiry': seconds_until_expiry,
            'auth_prefix': auth_prefix,
            'auth_routers': auth_router.auth_routers,
            'user_auths': request.session.get(SESSION_USER_AUTHS, {}),
            'brand_text': brand_text,
        })

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        message = str(exc)
        logging.error(f"validation_exception_handler: {message}")
        content = {'message': message}
        return JSONResponse(content=content, status_code=status.HTTP_422_UNPROCESSABLE_ENTITY)

    @app.get("/test")
    async def test() -> TestResponse:
        return TestResponse(message="Hello World")

    @app.get(HEALTH_PATH)
    async def health() -> TestResponse:
        return TestResponse(message="ok")

    if basic_username != '' and basic_password != '':
        # Added last, so it runs first: before routing, and before the /chat -> /api rewrite.
        # Covers the mounted /api and /chat apps too, unlike FastAPI's app-level dependencies.
        app.add_middleware(
            BasicAuthMiddleware,
            username=basic_username,
            password=basic_password,
            public_paths=frozenset({HEALTH_PATH}),
        )

    return app
