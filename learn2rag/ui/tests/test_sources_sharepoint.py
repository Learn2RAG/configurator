import tempfile
import unittest
from typing import Any

from bs4 import BeautifulSoup

import learn2rag.data
from .. import create_app

SHAREPOINT_FORM = {
    'type': 'sharepoint',
    'label': 'SharePoint',
    'client_id': 'client',
    'client_secret': 'secret',
    'tenant_id': '00000000-0000-0000-0000-000000000001',
    'document_library_id': 'library',
    'site_id': 'site',
    'user_auth_type': 'oauth',
    'failure_threshold': '5',
}


class SharepointSourceFormTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.app = create_app({'flask': {'instance_path': self.tmp.name}})
        self.client = self.app.test_client()

    def _sources(self) -> list[dict[str, Any]]:
        return list(learn2rag.data.get_all(self.app.instance_path, 'sources').values())

    def _post(self, **fields: str) -> str:
        response = self.client.post('/sources', data={**SHAREPOINT_FORM, **fields}, follow_redirects=True,
                                    headers={'Accept-Language': 'en'})
        return response.get_data(as_text=True)

    def _form(self, source_type: str) -> Any:
        page: Any = BeautifulSoup(self.client.get('/sources', headers={'Accept-Language': 'en'}).get_data(as_text=True),
                             'html.parser')
        hidden = page.find('input', attrs={'name': 'type', 'value': source_type})
        return hidden.find_parent('form')

    def test_sharepoint_form_has_auth_choice_without_oauth_fields(self) -> None:
        form = self._form('sharepoint')
        options = [option['value'] for option in form.find('select', attrs={'name': 'user_auth_type'}).find_all('option')]
        self.assertEqual(options, ['none', 'oauth'])
        for field in ('oauth_client_id', 'oauth_client_secret', 'oauth_authorize_url', 'oauth_access_token_url'):
            self.assertIsNone(form.find('input', attrs={'name': field}), field)
        self.assertNotIn('does not support access control', form.get_text())
        self.assertIn('/auth/oauth/callback', form.get_text())

    def test_sharepoint_form_fields(self) -> None:
        form = self._form('sharepoint')
        tenant = form.find('input', attrs={'name': 'tenant_id'})
        self.assertFalse(tenant.get('value'))
        self.assertTrue(form.find('input', attrs={'name': 'site_id'}).has_attr('required'))
        optional = form.find('h5', string='Optional')
        self.assertIn('site_id', [code.get_text() for code in optional.find_all_previous('code')])
        self.assertTrue(form.find('input', attrs={'name': 'recursive'}).has_attr('checked'))
        for field in ('object_ids', 'auth_with_token', 'reset_token'):
            self.assertIsNone(form.find('input', attrs={'name': field}), field)

    def test_secret_fields_are_masked(self) -> None:
        for source_type, field in (('sharepoint', 'client_secret'), ('drupal', 'oauth_client_secret')):
            secret = self._form(source_type).find('input', attrs={'name': field})
            self.assertEqual(secret.get('type'), 'password', field)
            self.assertEqual(secret.get('autocomplete'), 'new-password', field)
            self.assertIn('saved in plain text', secret.find_parent('div', class_='mb-3').get_text(), field)

    def test_drupal_form_keeps_oauth_fields(self) -> None:
        form = self._form('drupal')
        for field in ('oauth_client_id', 'oauth_client_secret', 'oauth_authorize_url', 'oauth_access_token_url'):
            self.assertIsNotNone(form.find('input', attrs={'name': field}), field)

    def test_oauth_source_is_saved_with_user_auth_type(self) -> None:
        self._post()
        self.assertEqual([source['user_auth_type'] for source in self._sources()], ['oauth'])

    def test_oauth_without_site_id_is_rejected(self) -> None:
        page = self._post(site_id='')
        self.assertEqual(self._sources(), [])
        self.assertIn('site_id is required', page)

    def test_oauth_with_placeholder_tenant_is_rejected(self) -> None:
        for tenant_id in ('common', 'Common', 'organizations', 'consumers', ''):
            page = self._post(tenant_id=tenant_id)
            self.assertEqual(self._sources(), [], tenant_id)
            self.assertIn('concrete tenant', page)

    def test_oauth_with_guid_or_domain_is_saved(self) -> None:
        self._post(tenant_id='00000000-0000-0000-0000-000000000001')
        self._post(tenant_id='contoso.onmicrosoft.com')
        self.assertEqual(len(self._sources()), 2)

    def test_without_oauth_common_stays_allowed(self) -> None:
        self._post(user_auth_type='none', tenant_id='common', site_id='')
        self.assertEqual([source['tenant_id'] for source in self._sources()], ['common'])


    def test_german_texts(self) -> None:
        page = self.client.get('/sources', headers={'Accept-Language': 'de'}).get_data(as_text=True)
        self.assertIn('Mit OAuth melden sich Nutzer im Chat', page)
        response = self.client.post('/sources', data={**SHAREPOINT_FORM, 'site_id': ''}, follow_redirects=True,
                                    headers={'Accept-Language': 'de'})
        self.assertIn('Mit OAuth ist das Feld site_id erforderlich.', response.get_data(as_text=True))
