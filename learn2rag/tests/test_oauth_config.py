from typing import Any

from ..userui.auth.oauth import discover_applications


def _discover(**loader: Any) -> dict[str, Any]:
    config = {'loaders': [{
        'loader_id': 'drupal',
        'user_auth_type': 'oauth',
        'oauth_client_id': 'test_client',
        'oauth_client_secret': 'test_secret',
        'base_url': 'http://localhost:3470/',
        **loader,
    }]}
    return next(discover_applications(config))[2]


def test_empty_urls_from_the_form_use_defaults() -> None:
    oauth_kwargs = _discover(oauth_authorize_url='', oauth_access_token_url='')
    assert oauth_kwargs['authorize_url'] == 'http://localhost:3470/oauth/authorize'
    assert oauth_kwargs['access_token_url'] == 'http://localhost:3470/oauth/token'


def test_configured_urls_are_kept() -> None:
    oauth_kwargs = _discover(oauth_authorize_url='https://sso.example.com/auth', oauth_access_token_url='https://sso.example.com/token')
    assert oauth_kwargs['authorize_url'] == 'https://sso.example.com/auth'
    assert oauth_kwargs['access_token_url'] == 'https://sso.example.com/token'


def test_default_scope_is_least_privilege() -> None:
    assert _discover()['client_kwargs'] == {'scope': 'authenticated'}
    assert _discover(oauth_scope='administrator')['client_kwargs'] == {'scope': 'administrator'}


SHAREPOINT = {
    'loader_id': 'sp',
    'loader_type': 'SharepointLoader',
    'label': 'SharePoint',
    'user_auth_type': 'oauth',
    'client_id': 'sp_client',
    'client_secret': 'sp_secret',
    'tenant_id': 'contoso.onmicrosoft.com',
    'site_id': 'site',
    'document_library_id': 'library',
}


def test_sharepoint_uses_microsoft_defaults_and_credentials_of_the_data_source() -> None:
    name, app, oauth_kwargs, session_entry = next(discover_applications({'loaders': [{
        **SHAREPOINT,
        # oauth_* fields are ignored for SharePoint
        'oauth_client_id': 'other_client',
        'oauth_client_secret': 'other_secret',
        'oauth_authorize_url': 'https://evil.example/authorize',
        'oauth_scope': 'administrator',
    }]}))
    assert name == 'sp'
    assert app['label'] == 'SharePoint'
    assert oauth_kwargs == {
        'client_id': 'sp_client',
        'client_secret': 'sp_secret',
        'server_metadata_url':
            'https://login.microsoftonline.com/contoso.onmicrosoft.com/v2.0/.well-known/openid-configuration',
        'client_kwargs': {'scope': 'openid profile'},
        'authorize_params': {'prompt': 'select_account'},
    }


def test_drupal_login_has_no_account_picker() -> None:
    assert 'authorize_params' not in _discover()


def test_sharepoint_without_credentials_is_skipped() -> None:
    assert list(discover_applications({'loaders': [{**SHAREPOINT, 'tenant_id': ''}]})) == []


def test_sharepoint_without_oauth_has_no_login() -> None:
    assert list(discover_applications({'loaders': [{**SHAREPOINT, 'user_auth_type': 'none'}]})) == []


def test_sharepoint_session_entry_keeps_only_oid_and_expiry() -> None:
    session_entry = next(discover_applications({'loaders': [SHAREPOINT]}))[3]
    token = {
        'access_token': 'a' * 2000,
        'id_token': 'i' * 2000,
        'refresh_token': 'r',
        'userinfo': {'oid': 'user-oid', 'exp': 1_800_000_000, 'name': 'User'},
    }
    assert session_entry(token) == {'oid': 'user-oid', 'expires_at': 1_800_000_000}


def test_sharepoint_session_entry_without_oid_fails() -> None:
    session_entry = next(discover_applications({'loaders': [SHAREPOINT]}))[3]
    try:
        session_entry({'access_token': 'a', 'userinfo': {'exp': 1}})
    except ValueError:
        return
    raise AssertionError('expected ValueError')


def test_drupal_session_entry_is_unchanged() -> None:
    config = {'loaders': [{
        'loader_id': 'drupal',
        'user_auth_type': 'oauth',
        'oauth_client_id': 'test_client',
        'oauth_client_secret': 'test_secret',
        'base_url': 'http://localhost:3470/',
    }]}
    session_entry = next(discover_applications(config))[3]
    token = {'access_token': 'a'}
    assert session_entry(token) == {'token': token}
