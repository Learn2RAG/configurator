import logging
import shutil
import tempfile
from contextlib import suppress
from pathlib import Path
from typing import Generator
from unittest import TestCase

import pytest
import yaml
from flask import Flask
from flask.testing import FlaskClient
from pydantic import ValidationError
from werkzeug.datastructures import MultiDict

from .. import create_app
from ...pipeline import llm

logger = logging.getLogger(__name__)

@pytest.fixture
def app() -> Generator[Flask]:
    logger.debug('Creating app')
    instance_path = tempfile.mkdtemp()
    app = create_app({
        'flask': {
            'instance_path': instance_path,
        },
    })
    app.testing = True
    with app.app_context():
        pass
    yield app
    shutil.rmtree(instance_path)


@pytest.fixture
def client(app: Flask) -> Generator[FlaskClient]:
    logger.debug('Creating test client')
    yield app.test_client()


class TestModels:
    def test_index(self, app: Flask, client: FlaskClient) -> None:
        res = client.get('/models')
        assert res.status_code == 200

    def test_create_remote(self, app: Flask, client: FlaskClient) -> None:
        client.post('/models', data={
            'api': llm.OpenAIClient.ID.value,
            'label': 'Test label',
            'model': 'test_model',
            'token': 'test_token',
            'url': 'http://пример.испытание/',
        })
        files = list((Path(app.instance_path) / 'data' / 'models').glob('*.yml'))
        assert len(files) == 1
        file = files[0]
        TestCase().assertDictEqual(yaml.safe_load(file.open()), {
            'api': llm.OpenAIClient.ID.value,
            'label': 'Test label',
            'model': 'test_model',
            'token': 'test_token',
            'url': 'http://xn--e1afmkfd.xn--80akhbyknj4f/',
        })

    def test_create_local(self, app: Flask, client: FlaskClient) -> None:
        client.post('/models', data={
            'api': llm.OllamaClient.ID.value,
            'label': 'Test label',
            'model': 'test_model',
        })
        files = list((Path(app.instance_path) / 'data' / 'models').glob('*.yml'))
        assert len(files) == 1
        file = files[0]
        TestCase().assertDictEqual(yaml.safe_load(file.open()), {
            'api': llm.OllamaClient.ID.value,
            'label': 'Test label',
            'model': 'test_model',
            'token': '',
            'url': 'http://127.0.0.1:11434/',
        })

    def test_create_unsupported(self, app: Flask, client: FlaskClient) -> None:
        with suppress(ValidationError):
            client.post('/models', data={
                'api': 'unsupported',
                'label': 'Test label',
                'model': 'test_model',
                'token': 'test_token',
                'url': 'http://пример.испытание/',
            })
        files = list((Path(app.instance_path) / 'data' / 'models').glob('*.yml'))
        assert len(files) == 0

    def test_sanitize(self, app: Flask, client: FlaskClient) -> None:
        client.post('/models', data={
            'api': llm.OpenAIClient.ID.value,
            'label': ' Test label ',
            'model': ' test_model ',
            'token': ' test_token ',
            'url': ' http://пример.испытание/ ',
        })
        files = list((Path(app.instance_path) / 'data' / 'models').glob('*.yml'))
        assert len(files) == 1
        file = files[0]
        TestCase().assertDictEqual(yaml.safe_load(file.open()), {
            'api': llm.OpenAIClient.ID.value,
            'label': 'Test label',
            'model': 'test_model',
            'token': 'test_token',
            'url': 'http://xn--e1afmkfd.xn--80akhbyknj4f/',
        })


class TestSources:
    def test_index(self, app: Flask, client: FlaskClient) -> None:
        res = client.get('/sources')
        assert res.status_code == 200

    def test_create_unsupported(self, app: Flask, client: FlaskClient) -> None:
        with suppress(ValidationError):
            client.post('/sources', data={
                'label': 'Test label',
                'failure_threshold': '5',
                'type': 'unsupported',
            })
        files = list((Path(app.instance_path) / 'data' / 'sources').glob('*.yml'))
        assert len(files) == 0

    def test_create_local(self, app: Flask, client: FlaskClient) -> None:
        client.post('/sources', data={
            'label': 'Test label',
            'failure_threshold': '5',
            'type': 'local',
            'path': app.instance_path,
        })
        files = list((Path(app.instance_path) / 'data' / 'sources').glob('*.yml'))
        assert len(files) == 1
        file = files[0]
        TestCase().assertDictEqual(yaml.safe_load(file.open()), {
            'label': 'Test label',
            'failure_threshold': 5,
            'type': 'local',
            'path': app.instance_path,
        })

    def test_sanitize_local(self, app: Flask, client: FlaskClient) -> None:
        client.post('/sources', data={
            'label': ' Test label ',
            'failure_threshold': ' 5 ',
            'type': 'local',
            'path': f' {app.instance_path} ',
        })
        files = list((Path(app.instance_path) / 'data' / 'sources').glob('*.yml'))
        assert len(files) == 1
        file = files[0]
        TestCase().assertDictEqual(yaml.safe_load(file.open()), {
            'label': 'Test label',
            'failure_threshold': 5,
            'type': 'local',
            'path': app.instance_path,
        })

    def test_create_web(self, app: Flask, client: FlaskClient) -> None:
        client.post('/sources', data={
            'label': 'Test label',
            'failure_threshold': '5',
            'type': 'web',
            'url': 'http://пример.испытание',
            'depth': '-1',
        })
        files = list((Path(app.instance_path) / 'data' / 'sources').glob('*.yml'))
        assert len(files) == 1
        file = files[0]
        TestCase().assertDictEqual(yaml.safe_load(file.open()), {
            'label': 'Test label',
            'failure_threshold': 5,
            'type': 'web',
            'url': 'http://xn--e1afmkfd.xn--80akhbyknj4f/',
            'depth': -1,
        })

    def test_sanitize_web(self, app: Flask, client: FlaskClient) -> None:
        client.post('/sources', data={
            'label': ' Test label ',
            'failure_threshold': ' 5 ',
            'type': 'web',
            'url': ' http://пример.испытание ',
            'depth': ' -1 ',
        })
        files = list((Path(app.instance_path) / 'data' / 'sources').glob('*.yml'))
        assert len(files) == 1
        file = files[0]
        TestCase().assertDictEqual(yaml.safe_load(file.open()), {
            'label': 'Test label',
            'failure_threshold': 5,
            'type': 'web',
            'url': 'http://xn--e1afmkfd.xn--80akhbyknj4f/',
            'depth': -1,
        })

    def test_create_drupal_single_contenttype(self, app: Flask, client: FlaskClient) -> None:
        client.post('/sources', data={
            'label': 'Test label',
            'failure_threshold': '5',
            'type': 'drupal',
            'base_url': 'http://пример.испытание',
            'content_types': 'one',
            'auth_type': 'oauth',
            'oauth_import_scope': '',
            'oauth_client_id': 'test_id',
            'oauth_client_secret': 'test_secret',
            'oauth_authorize_url': 'http://пример.испытание/oauth/authorize',
            'oauth_access_token_url': 'http://пример.испытание/oauth/token',
        })
        files = list((Path(app.instance_path) / 'data' / 'sources').glob('*.yml'))
        assert len(files) == 1
        file = files[0]
        assert yaml.safe_load(file.open()) == {
            'label': 'Test label',
            'failure_threshold': 5,
            'type': 'drupal',
            'base_url': 'http://xn--e1afmkfd.xn--80akhbyknj4f/',
            'content_types': ['one'],
            'auth_type': 'oauth',
            'username': '',
            'password': '',
            'token': '',
            'oauth_import_scope': '',
            'oauth_client_id': 'test_id',
            'oauth_client_secret': 'test_secret',
            'oauth_authorize_url': 'http://xn--e1afmkfd.xn--80akhbyknj4f/oauth/authorize',
            'oauth_access_token_url': 'http://xn--e1afmkfd.xn--80akhbyknj4f/oauth/token',
            'user_auth_type': 'none',
        }

    def test_create_drupal_multiple_contenttype(self, app: Flask, client: FlaskClient) -> None:
        client.post('/sources', data={
            'label': 'Test label',
            'failure_threshold': '5',
            'type': 'drupal',
            'base_url': 'http://пример.испытание',
            'content_types': 'one, two,three',
            'auth_type': 'none',
            'oauth_import_scope': '',
            'oauth_client_id': '',
            'oauth_client_secret': '',
            'oauth_authorize_url': '',
            'oauth_access_token_url': '',
        })
        files = list((Path(app.instance_path) / 'data' / 'sources').glob('*.yml'))
        assert len(files) == 1
        file = files[0]
        assert yaml.safe_load(file.open()) == {
            'label': 'Test label',
            'failure_threshold': 5,
            'type': 'drupal',
            'base_url': 'http://xn--e1afmkfd.xn--80akhbyknj4f/',
            'content_types': ['one', 'two', 'three'],
            'auth_type': 'none',
            'username': '',
            'password': '',
            'token': '',
            'oauth_import_scope': '',
            'oauth_client_id': '',
            'oauth_client_secret': '',
            'oauth_authorize_url': '',
            'oauth_access_token_url': '',
            'user_auth_type': 'none',
        }

    def test_sanitize_drupal(self, app: Flask, client: FlaskClient) -> None:
        client.post('/sources', data={
            'label': ' Test label ',
            'failure_threshold': ' 5 ',
            'type': 'drupal',
            'base_url': ' http://пример.испытание ',
            'content_types': ' one ',
            'auth_type': 'oauth',
            'username': ' test_username ',
            'password': ' test_password ',
            'token': ' test_token ',
            'oauth_import_scope': ' test_scope ',
            'oauth_client_id': ' test_id ',
            'oauth_client_secret': ' test_secret ',
            'oauth_authorize_url': ' http://пример.испытание/oauth/authorize ',
            'oauth_access_token_url': ' http://пример.испытание/oauth/token ',
        })
        files = list((Path(app.instance_path) / 'data' / 'sources').glob('*.yml'))
        assert len(files) == 1
        file = files[0]
        assert yaml.safe_load(file.open()) == {
            'label': 'Test label',
            'failure_threshold': 5,
            'type': 'drupal',
            'base_url': 'http://xn--e1afmkfd.xn--80akhbyknj4f/',
            'content_types': ['one'],
            'auth_type': 'oauth',
            'username': 'test_username',
            'password': 'test_password',
            'token': 'test_token',
            'oauth_import_scope': 'test_scope',
            'oauth_client_id': 'test_id',
            'oauth_client_secret': 'test_secret',
            'oauth_authorize_url': 'http://xn--e1afmkfd.xn--80akhbyknj4f/oauth/authorize',
            'oauth_access_token_url': 'http://xn--e1afmkfd.xn--80akhbyknj4f/oauth/token',
            'user_auth_type': 'none',
        }

    def test_create_mediawiki(self, app: Flask, client: FlaskClient) -> None:
        client.post('/sources', data={
            'label': 'Test label',
            'failure_threshold': '5',
            'type': 'mediawiki',
            'base_url': 'http://пример.испытание',
            'auth_type': 'basic',
            'username': 'test_username',
            'password': 'test_password',
            'token': 'test_token',
        })
        files = list((Path(app.instance_path) / 'data' / 'sources').glob('*.yml'))
        assert len(files) == 1
        file = files[0]
        assert yaml.safe_load(file.open()) == {
            'label': 'Test label',
            'failure_threshold': 5,
            'type': 'mediawiki',
            'base_url': 'http://xn--e1afmkfd.xn--80akhbyknj4f/',
            'auth_type': 'basic',
            'username': 'test_username',
            'password': 'test_password',
            'token': 'test_token',
        }


    def test_sanitize_mediawiki(self, app: Flask, client: FlaskClient) -> None:
        client.post('/sources', data={
            'label': ' Test label ',
            'failure_threshold': ' 5 ',
            'type': 'mediawiki',
            'base_url': ' http://пример.испытание ',
            'auth_type': 'basic',
            'username': ' test_username ',
            'password': ' test_password ',
            'token': ' test_token ',
        })
        files = list((Path(app.instance_path) / 'data' / 'sources').glob('*.yml'))
        assert len(files) == 1
        file = files[0]
        assert yaml.safe_load(file.open()) == {
            'label': 'Test label',
            'failure_threshold': 5,
            'type': 'mediawiki',
            'base_url': 'http://xn--e1afmkfd.xn--80akhbyknj4f/',
            'auth_type': 'basic',
            'username': 'test_username',
            'password': 'test_password',
            'token': 'test_token',
        }

    def test_create_sharepoint(self, app: Flask, client: FlaskClient) -> None:
        data = MultiDict([
            ('label', 'Test label'),
            ('failure_threshold', '5'),
            ('type', 'sharepoint'),
            ('client_id', 'test_id'),
            ('client_secret', 'test_secret'),
            ('tenant_id', 'test_tenant'),
            ('document_library_id', 'test_library'),
            ('recursive', 'True'),
            ('auth_with_token', 'True'),
            ('reset_token', 'True'),
            ('object_ids', 'object1'),
            ('object_ids', 'object2'),
        ])
        client.post('/sources', data=data)
        files = list((Path(app.instance_path) / 'data' / 'sources').glob('*.yml'))
        assert len(files) == 1
        file = files[0]
        assert yaml.safe_load(file.open()) == {
            'label': 'Test label',
            'failure_threshold': 5,
            'type': 'sharepoint',
            'client_id': 'test_id',
            'client_secret': 'test_secret',
            'tenant_id': 'test_tenant',
            'document_library_id': 'test_library',
            'folder_path': '',
            'folder_id': '',
            'site_id': '',
            'recursive': True,
            'auth_with_token': True,
            'reset_token': True,
            'object_ids': ['object1', 'object2'],
            'user_auth_type': 'none',
        }


    def test_create_minimal_sharepoint(self, app: Flask, client: FlaskClient) -> None:
        data = MultiDict([
            ('label', 'Test label'),
            ('failure_threshold', '5'),
            ('type', 'sharepoint'),
            ('client_id', 'test_id'),
            ('client_secret', 'test_secret'),
            ('tenant_id', 'test_tenant'),
            ('document_library_id', 'test_library'),
            ('object_ids', ''),
            ('object_ids', ''),
        ])
        client.post('/sources', data=data)
        files = list((Path(app.instance_path) / 'data' / 'sources').glob('*.yml'))
        assert len(files) == 1
        file = files[0]
        assert yaml.safe_load(file.open()) == {
            'label': 'Test label',
            'failure_threshold': 5,
            'type': 'sharepoint',
            'client_id': 'test_id',
            'client_secret': 'test_secret',
            'tenant_id': 'test_tenant',
            'document_library_id': 'test_library',
            'folder_path': '',
            'folder_id': '',
            'site_id': '',
            'recursive': False,
            'auth_with_token': False,
            'reset_token': False,
            'object_ids': [],
            'user_auth_type': 'none',
        }


    def test_sanitize_sharepoint(self, app: Flask, client: FlaskClient) -> None:
        data = MultiDict([
            ('label', ' Test label '),
            ('failure_threshold', ' 5 '),
            ('type', 'sharepoint'),
            ('client_id', ' test_id '),
            ('client_secret', ' test_secret '),
            ('tenant_id', ' test_tenant '),
            ('document_library_id', ' test_library '),
            ('recursive', 'True'),
            ('auth_with_token', 'True'),
            ('reset_token', 'True'),
            ('object_ids', ' object1 '),
            ('object_ids', ' object2 '),
        ])
        client.post('/sources', data=data)
        files = list((Path(app.instance_path) / 'data' / 'sources').glob('*.yml'))
        assert len(files) == 1
        file = files[0]
        assert yaml.safe_load(file.open()) == {
            'label': 'Test label',
            'failure_threshold': 5,
            'type': 'sharepoint',
            'client_id': 'test_id',
            'client_secret': 'test_secret',
            'tenant_id': 'test_tenant',
            'document_library_id': 'test_library',
            'folder_path': '',
            'folder_id': '',
            'site_id': '',
            'recursive': True,
            'auth_with_token': True,
            'reset_token': True,
            'object_ids': ['object1', 'object2'],
            'user_auth_type': 'none',
        }


    def test_create_jira(self, app: Flask, client: FlaskClient) -> None:
        client.post('/sources', data={
            'label': 'Test label',
            'failure_threshold': '5',
            'type': 'jira',
            'auth_type': 'basic',
            'username': 'test_username',
            'password': 'test_password',
            'token': 'test_token',
            'base_url': 'http://пример.испытание',
            'projects': 'one, two,three',
            'issue_types': 'bug',
            'include_comments': 'yes',
            'page_size': '42',
            'jql': '',
        })
        files = list((Path(app.instance_path) / 'data' / 'sources').glob('*.yml'))
        assert len(files) == 1
        file = files[0]
        assert yaml.safe_load(file.open()) == {
            'label': 'Test label',
            'failure_threshold': 5,
            'type': 'jira',
            'auth_type': 'basic',
            'username': 'test_username',
            'password': 'test_password',
            'token': 'test_token',
            'base_url': 'http://xn--e1afmkfd.xn--80akhbyknj4f/',
            'projects': ['one', 'two', 'three'],
            'issue_types': ['bug'],
            'include_comments': True,
            'page_size': 42,
            'jql': '',
        }


    def test_sanitize_jira(self, app: Flask, client: FlaskClient) -> None:
        client.post('/sources', data={
            'label': ' Test label ',
            'failure_threshold': ' 5 ',
            'type': 'jira',
            'auth_type': 'basic',
            'username': ' test_username ',
            'password': ' test_password ',
            'token': ' test_token ',
            'base_url': ' http://пример.испытание ',
            'projects': ' one , two,three ',
            'issue_types': ' bug , feature ',
            'include_comments': 'yes',
            'page_size': ' 42 ',
            'jql': '',
        })
        files = list((Path(app.instance_path) / 'data' / 'sources').glob('*.yml'))
        assert len(files) == 1
        file = files[0]
        assert yaml.safe_load(file.open()) == {
            'label': 'Test label',
            'failure_threshold': 5,
            'type': 'jira',
            'auth_type': 'basic',
            'username': 'test_username',
            'password': 'test_password',
            'token': 'test_token',
            'base_url': 'http://xn--e1afmkfd.xn--80akhbyknj4f/',
            'projects': ['one', 'two', 'three'],
            'issue_types': ['bug', 'feature'],
            'include_comments': True,
            'page_size': 42,
            'jql': '',
        }


class TestPipelines():
    def test_index(self, app: Flask, client: FlaskClient) -> None:
        res = client.get('/pipelines')
        assert res.status_code == 200

    def test_create(self, app: Flask, client: FlaskClient) -> None:
        storage_path = str(Path(app.instance_path) / 'storage')
        data = MultiDict([
            ('label', 'Test label'),
            ('storage_path', storage_path),
            ('language_model', 'model_1'),
            ('sources', 'source_1'),
            ('sources', 'source_2'),
            ('import_schedule_interval_hours', '0.5'),
            ('chat_proxy_url', 'http://пример.испытание'),
            ('ports', '1234'),
            ('ports', '1235'),
        ])
        client.post('/pipelines', data=data)
        files = list((Path(app.instance_path) / 'data' / 'pipelines').glob('*.yml'))
        assert len(files) == 1
        file = files[0]
        TestCase().assertDictEqual(yaml.safe_load(file.open()), {
            'label': 'Test label',
            'storage_path': storage_path,
            'language_model': 'model_1',
            'sources': ['source_1', 'source_2'],
            'import_schedule_interval_hours': 0.5,
            'chat_proxy_url': 'http://xn--e1afmkfd.xn--80akhbyknj4f/',
            'ports': [1234, 1235],
        })

    def test_create_minimal(self, app: Flask, client: FlaskClient) -> None:
        storage_path = str(Path(app.instance_path) / 'storage')
        data = MultiDict([
            ('label', 'Test label'),
            ('storage_path', storage_path),
            ('language_model', 'model_1'),
            ('sources', 'source_1'),
            ('sources', 'source_2'),
            ('import_schedule_interval_hours', '5'),
            ('chat_proxy_url', ''),
            ('ports', ''),
            ('ports', ''),
        ])
        client.post('/pipelines', data=data)
        files = list((Path(app.instance_path) / 'data' / 'pipelines').glob('*.yml'))
        assert len(files) == 1
        file = files[0]
        TestCase().assertDictEqual(yaml.safe_load(file.open()), {
            'label': 'Test label',
            'storage_path': storage_path,
            'language_model': 'model_1',
            'sources': ['source_1', 'source_2'],
            'import_schedule_interval_hours': 5.0,
            'chat_proxy_url': '',
            'ports': [],
        })

    def test_sanitize(self, app: Flask, client: FlaskClient) -> None:
        storage_path = str(Path(app.instance_path) / 'storage')
        data = MultiDict([
            ('label', ' Test label '),
            ('storage_path', f' {storage_path} '),
            ('language_model', 'model_1'),
            ('sources', 'source_1'),
            ('sources', 'source_2'),
            ('import_schedule_interval_hours', ' 0.5 '),
            ('chat_proxy_url', ' http://пример.испытание '),
            ('ports', ' 1234 '),
            ('ports', ' 1235 '),
        ])
        client.post('/pipelines', data=data)
        files = list((Path(app.instance_path) / 'data' / 'pipelines').glob('*.yml'))
        assert len(files) == 1
        file = files[0]
        TestCase().assertDictEqual(yaml.safe_load(file.open()), {
            'label': 'Test label',
            'storage_path': storage_path,
            'language_model': 'model_1',
            'sources': ['source_1', 'source_2'],
            'import_schedule_interval_hours': 0.5,
            'chat_proxy_url': 'http://xn--e1afmkfd.xn--80akhbyknj4f/',
            'ports': [1234, 1235],
        })
