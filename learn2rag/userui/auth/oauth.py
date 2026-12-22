from typing import Any, Callable, Generator, Mapping
import logging
import secrets

from authlib.integrations.starlette_client import OAuth
from fastapi import HTTPException, Request, status
from fastapi.responses import RedirectResponse

from ...utils.user_auth_types import MicrosoftUserAuth, UserAuth
from .utils import AuthImplRouter

logger = logging.getLogger(__name__)


SessionEntryFactory = Callable[[Mapping[str, Any]], UserAuth]

MICROSOFT_LOGIN_URL = 'https://login.microsoftonline.com'


def _drupal_session_entry(token: Mapping[str, Any]) -> dict[str, Any]:
    return {'token': token}


def _microsoft_session_entry(token: Mapping[str, Any]) -> MicrosoftUserAuth:
    """Keep only the Object ID and the expiry of the validated ID token.

    The Microsoft tokens together exceed the 4 KB cookie limit, and the authorization filter
    only needs the Object ID, because it checks the permissions with the app token.
    """
    claims = token.get('userinfo') or {}
    oid = claims.get('oid')
    expires_at = claims.get('exp')
    if not oid or not expires_at:
        raise ValueError('The ID token contains no oid or exp claim')
    return {'oid': str(oid), 'expires_at': int(expires_at)}


def _discover_sharepoint(loader_config: Mapping[str, Any]) -> tuple[dict[str, str], dict[str, Any]] | None:
    """Login with the app registration of the data source; oauth_* fields are not used for SharePoint."""
    name = loader_config['loader_id']
    client_id = loader_config.get('client_id', '')
    client_secret = loader_config.get('client_secret', '')
    tenant_id = loader_config.get('tenant_id', '')
    if not client_id or not client_secret or not tenant_id:
        logger.warning('SharePoint data source %s needs client_id, client_secret and tenant_id for the login', name)
        return None
    url = f'{MICROSOFT_LOGIN_URL}/{tenant_id}'
    logger.info('Discovered Microsoft login: %s (%s), client_id=%s', name, url, client_id)
    return {
        'label': loader_config.get('label') or url,
        'type': 'OAuth',
        'url': url,
    }, {
        'client_id': client_id,
        'client_secret': client_secret,
        'server_metadata_url': f'{url}/v2.0/.well-known/openid-configuration',
        'client_kwargs': {'scope': 'openid profile'},
        # Always show the account picker instead of silently using the last active Microsoft account
        'authorize_params': {'prompt': 'select_account'},
    }


def _discover_drupal(loader_config: Mapping[str, Any]) -> tuple[dict[str, str], dict[str, Any]] | None:
    name = loader_config['loader_id']
    client_id = loader_config.get('oauth_client_id', '')
    client_secret = loader_config.get('oauth_client_secret', '')
    base_url = loader_config.get('base_url', '')
    # The UI stores empty form fields as '', which must also fall back to the defaults
    authorize_url = loader_config.get('oauth_authorize_url') or base_url.rstrip('/') + '/oauth/authorize'
    access_token_url = loader_config.get('oauth_access_token_url') or base_url.rstrip('/') + '/oauth/token'

    scope = loader_config.get('oauth_scope') or 'authenticated'

    if client_id != '' and client_secret != '' and (base_url != '' or authorize_url != ''):
        info_url = base_url or authorize_url
        logger.info('Discovered OAuth application: %s (%s), client_id=%s, scope=%s)', name, info_url, client_id,
                    scope)
        return {
            'label': loader_config.get('label', info_url),
            'type': 'OAuth',
            'url': info_url,
        }, {
            'client_id': client_id,
            'client_secret': client_secret,
            'authorize_url': authorize_url,
            'access_token_url': access_token_url,
            'client_kwargs': {'scope': scope},
        }
    return None


def discover_applications(import_config: Mapping[str, Any]) -> Generator[
    tuple[str, dict[str, str], dict[str, Any], SessionEntryFactory], None, None]:
    """Yield name, display info, Authlib arguments and the "token -> session entry" function per OAuth data source."""
    for loader_config in import_config['loaders']:
        if loader_config.get('user_auth_type', 'none') != 'oauth':
            continue
        session_entry: SessionEntryFactory
        loader_type = loader_config.get('loader_type')
        if loader_type == 'SharepointLoader':
            discovered = _discover_sharepoint(loader_config)
            session_entry = _microsoft_session_entry
        elif loader_type == 'DrupalLoader':
            discovered = _discover_drupal(loader_config)
            session_entry = _drupal_session_entry
        else:
            logger.error('Data source %s has the loader type %r, which does not support the OAuth login',
                         loader_config.get('loader_id'), loader_type)
            continue
        if discovered is not None:
            app, oauth_kwargs = discovered
            yield loader_config['loader_id'], app, oauth_kwargs, session_entry


class OAuthRouter(AuthImplRouter):
    def __init__(self) -> None:
        super().__init__()
        self.applications: dict[str, dict[str, str]] = {}

    def registered_applications(self) -> Mapping[str, Mapping[str, str]]:
        return self.applications


def build_router(import_config: Mapping[str, Any], login_handler: Callable[[Request, str, UserAuth], None], logout_handler: Callable[[Request, str], None]) -> AuthImplRouter:
    router = OAuthRouter()

    oauth = OAuth()
    session_entries: dict[str, SessionEntryFactory] = {}
    for name, app, oauth_kwargs, session_entry in discover_applications(import_config):
        oauth.register(name, **oauth_kwargs)
        router.applications[name] = app
        session_entries[name] = session_entry

    @router.post('/{name}/login')
    async def login(name: str, request: Request) -> Any:
        provider = getattr(oauth, name)
        redirect_uri = request.url_for('oauth_callback')
        state = name + ':' + secrets.token_hex()
        return await provider.authorize_redirect(request, redirect_uri, state=state)

    @router.get('/callback')
    async def oauth_callback(request: Request) -> Any:
        name = request.query_params['state'].split(':')[0]
        provider = getattr(oauth, name)
        try:
            token = await provider.authorize_access_token(request)
            entry = session_entries[name](token)
        except Exception as e:
            logger.error('OAuth authentication failed for %s: %s', name, e)
            raise HTTPException(status_code=400, detail='Callback failed') from e
        logger.info('OAuth authentication succeeded for %s', name)
        login_handler(request, name, entry)
        return RedirectResponse('../..')

    @router.post('/{name}/logout')
    async def logout(name: str, request: Request) -> Any:
        logout_handler(request, name)
        return RedirectResponse(
            '../../..',
            status_code=status.HTTP_303_SEE_OTHER,
        )

    return router
