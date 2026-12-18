import argparse
import logging
import os
import secrets
from pathlib import Path

import uvicorn

from .app import SESSION_SECRET_ENV, build_app


class ArgumentParser(argparse.ArgumentParser):
    def __init__(self) -> None:
        super().__init__()
        self.add_argument('--host', type=str, default='127.0.0.1')
        self.add_argument('--port', type=int, default=9001)
        self.add_argument('--forwarded-allow-ips', default=None)
        self.add_argument('--tls-certfile', default=None)
        self.add_argument('--tls-keyfile', default=None)
        self.add_argument('--basic-username', type=str, default='')
        self.add_argument('--basic-password', type=str, default='')
        self.add_argument('--brand-text', default=None)
        self.add_argument('--session-secret-file', type=Path, default=None,
                          help=f'file with the session secret, unless {SESSION_SECRET_ENV} is set; '
                               'created if missing, so logins survive restarts')


def load_session_secret(path: Path | None) -> str | None:
    """Return the session secret: ``USERUI_SESSION_SECRET`` if set, else read it from `path`, creating it with a
    random one on first use."""
    if configured := os.environ.get(SESSION_SECRET_ENV):
        return configured
    if path is None:
        return None
    try:
        secret = path.read_text().strip()
        if secret:
            return secret
    except FileNotFoundError:
        pass
    secret = secrets.token_urlsafe(32)
    # Only readable by the user running the chat
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w') as file:
        file.write(secret)
    logging.info('Created session secret file %s', path)
    return secret


def main(args: argparse.Namespace) -> None:
    # TODO use uvicorn.config.Config
    app = build_app(
        basic_username=args.basic_username,
        basic_password=args.basic_password,
        brand_text=args.brand_text,
        session_secret=load_session_secret(args.session_secret_file),
    )
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        forwarded_allow_ips=args.forwarded_allow_ips,
        ssl_certfile=args.tls_certfile,
        ssl_keyfile=args.tls_keyfile,
        log_level='debug',
    )
