import unittest
from pathlib import Path
from typing import Any

import jinja2
import yaml


PIPELINES_TEMPLATE_PATH = Path(__file__).parent.parent / 'templates' / 'compose' / 'pipelines'
CHAT_TEMPLATES = ['pipeline', 'continuous']


def _render(template_name: str, chat_config: dict[str, Any]) -> dict[str, Any]:
    template = (PIPELINES_TEMPLATE_PATH / f'{template_name}.yml').read_text()
    context = {'config': {'CHAT': chat_config}, 'pipeline': {}, 'language_model': {}, 'import_config': {},
               'optimization_registry': {}, 'ports': {}}
    content = yaml.safe_load(jinja2.Template(template).render(context))
    [environment] = [service['environment'] for service in content['services'].values()
                     if 'USERUI_SESSION_SECRET' in service.get('environment', {})]
    return environment


class SessionSecretTemplateTestCase(unittest.TestCase):
    """The chat gets the configured session secret; without one it falls back to the generated secret file."""

    def test_unrendered_template_is_valid_yaml(self) -> None:
        # The admin UI reads the ports from the unrendered template
        for name in CHAT_TEMPLATES:
            with self.subTest(name):
                yaml.safe_load((PIPELINES_TEMPLATE_PATH / f'{name}.yml').read_text())

    def test_missing_or_empty_secret_is_empty(self) -> None:
        # An empty value makes the chat use the secret file instead of signing cookies with 'None'
        for name in CHAT_TEMPLATES:
            for chat_config in [{}, {'session-secret': None}, {'session-secret': ''}]:
                with self.subTest(name, chat_config=chat_config):
                    self.assertEqual(_render(name, chat_config)['USERUI_SESSION_SECRET'], '')

    def test_secret_with_quotes(self) -> None:
        secret = 'it\'s: "secret" #1'
        for name in CHAT_TEMPLATES:
            with self.subTest(name):
                self.assertEqual(_render(name, {'session-secret': secret})['USERUI_SESSION_SECRET'], secret)
