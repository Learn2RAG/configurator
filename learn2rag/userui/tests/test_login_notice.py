import time
import unittest
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from jinja2 import Environment, FileSystemLoader

from ...utils.user_auth import is_logged_in, seconds_until_expiry
from ..ai_notice import ai_notice, login_notice
from ..auth import build_router

USERUI = Path(__file__).parent.parent
TEMPLATES = [USERUI / 'templates', USERUI.parent / 'bootstrap' / 'templates']

SHAREPOINT = {
    'loader_id': 'sp',
    'loader_type': 'SharepointLoader',
    'label': 'SharePoint',
    'user_auth_type': 'oauth',
    'client_id': 'sp_client',
    'client_secret': 'sp_secret',
    'tenant_id': 'contoso.onmicrosoft.com',
}
DRUPAL = {
    'loader_id': 'drupal',
    'label': 'Intranet',
    'user_auth_type': 'oauth',
    'oauth_client_id': 'c',
    'oauth_client_secret': 's',
    'base_url': 'http://drupal.example',
}


def _render(user_auths: dict[str, Any], loaders: list[dict[str, Any]] | None = None, language: str = 'en') -> Any:
    router = build_router({'loaders': [SHAREPOINT] if loaders is None else loaders},
                          lambda request, name, entry: None, lambda request, name: None)
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=True)
    env.globals['url_for'] = lambda name, **kwargs: '/static/' + kwargs.get('path', '')
    html = env.get_template('index.html').render(
        html_lang=language,
        ai_notice=ai_notice(language),
        login_notice=login_notice(language),
        is_logged_in=is_logged_in,
        seconds_until_expiry=seconds_until_expiry,
        auth_prefix='/auth',
        auth_routers=router.auth_routers,
        user_auths=user_auths,
        brand_text=None,
    )
    return BeautifulSoup(html, 'html.parser')


def _visible(element: Any) -> bool:
    return 'd-none' not in (element.get('class') or [])


def _banner_lines(page: Any) -> list[str]:
    banner = page.find(id='login-notice')
    if not _visible(banner):
        return []
    return [line.span.get_text(strip=True) for line in banner.find_all(attrs={'data-login-state': 'out'})
            if _visible(line)]


class LoginNoticeTestCase(unittest.TestCase):
    def test_not_logged_in(self) -> None:
        self.assertEqual(_banner_lines(_render({})),
                         ['You are not logged in at “SharePoint”. Content from it is missing in the answers.'])

    def test_expired(self) -> None:
        page = _render({'sp': {'oid': 'u', 'expires_at': time.time() - 10}})
        self.assertEqual(len(_banner_lines(page)), 1)
        entry = page.find('li', attrs={'data-login-name': 'sp', 'data-login-state': 'out'})
        self.assertTrue(_visible(entry))
        self.assertIsNone(page.find('li', attrs={'data-login-state': 'in'}))

    def test_logged_in_everywhere(self) -> None:
        page = _render({'sp': {'oid': 'u', 'expires_at': time.time() + 3600}})
        self.assertEqual(_banner_lines(page), [])
        self.assertTrue(_visible(page.find('li', attrs={'data-login-state': 'in'})))
        self.assertFalse(_visible(page.find('li', attrs={'data-login-state': 'out'})))

    def test_only_sources_without_login_are_named(self) -> None:
        page = _render({'drupal': {'token': {'access_token': 'x'}}}, loaders=[SHAREPOINT, DRUPAL])
        lines = _banner_lines(page)
        self.assertEqual(len(lines), 1)
        self.assertIn('SharePoint', lines[0])

    def test_no_oauth_sources(self) -> None:
        page = _render({}, loaders=[])
        self.assertEqual(_banner_lines(page), [])

    def test_german(self) -> None:
        self.assertEqual(_banner_lines(_render({}, language='de')),
                         ['Sie sind bei „SharePoint“ nicht angemeldet. Inhalte daraus fehlen in den Antworten.'])

    def test_remaining_time_is_in_the_page(self) -> None:
        page = _render({'sp': {'oid': 'u', 'expires_at': time.time() + 600}})
        entry = page.find('li', attrs={'data-login-state': 'in'})
        self.assertTrue(590 <= int(entry['data-login-expires-in']) <= 600)
        # The hidden "not logged in" variant is already in the page for the switch
        self.assertIsNotNone(page.find(id='login-notice').find(attrs={'data-login-name': 'sp'}))

    def test_drupal_login_without_expiry_has_no_remaining_time(self) -> None:
        page = _render({'drupal': {'token': {'access_token': 'x'}}}, loaders=[DRUPAL])
        self.assertFalse(page.find('li', attrs={'data-login-state': 'in'}).has_attr('data-login-expires-in'))
