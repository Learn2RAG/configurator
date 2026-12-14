import os
import unittest
from typing import Any
from unittest import mock

import httpx
import ollama
import openai
from pydantic import SecretStr

from .. import llm, llm_probe
from ..llm import DEFAULT_OLLAMA_NUM_CTX, DEFAULT_TEMPERATURE, OllamaClient, OpenAIClient, _parse_temperature


def _openai_status_error(cls: type[openai.APIStatusError], status: int, body: str,
                         content_type: str = 'application/json') -> openai.APIStatusError:
    request = httpx.Request('POST', 'https://example.com/v1/chat/completions')
    response = httpx.Response(status, text=body, headers={'content-type': content_type}, request=request)
    return cls(body, response=response, body=None)


class FakeChatModel:
    def __init__(self, error: BaseException | None) -> None:
        self.error = error

    def invoke(self, _: Any) -> Any:
        if self.error is not None:
            raise self.error
        return mock.Mock(content='OK')


def fake_client(errors: list[BaseException | None]) -> tuple[Any, list[dict[str, Any]]]:
    '''Returns a client class failing with errors in the order of calls, and the list of used kwargs'''
    calls: list[dict[str, Any]] = []

    class FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            calls.append(kwargs)
            self.chat_model = FakeChatModel(errors[len(calls) - 1])

    return FakeClient, calls


def unsupported() -> openai.APIStatusError:
    return _openai_status_error(openai.BadRequestError, 400, '{"error": {"message": "Unsupported value"}}')


class ProbeModelTestCase(unittest.TestCase):
    def probe(self, errors: list[BaseException | None]) -> tuple[llm_probe.ProbeResult, list[dict[str, Any]]]:
        client, calls = fake_client(errors)
        with mock.patch.dict(llm.llms, {llm.LLMApi.Fake: client}):
            result = llm_probe.probe_model(api=llm.LLMApi.Fake, url='https://example.com/v1', token='t', model='m')
        return result, calls

    def test_first_step(self) -> None:
        result, calls = self.probe([None])
        self.assertTrue(result.ok)
        self.assertEqual(result.settings, {'reasoning': False, 'temperature': 0.0})
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]['max_tokens'], llm_probe.PROBE_MAX_TOKENS)

    def test_defaults(self) -> None:
        result, calls = self.probe([unsupported(), None])
        self.assertEqual(result.settings, {'temperature': 'default'})
        self.assertEqual(calls[-1]['reasoning'], None)
        self.assertEqual(calls[-1]['temperature'], None)

    def test_all_rejected(self) -> None:
        steps = llm_probe.probe_steps('m', None)
        result, calls = self.probe([unsupported()] * len(steps))
        self.assertFalse(result.ok)
        self.assertEqual(result.error, llm_probe.UNSUPPORTED)
        self.assertEqual(len(calls), len(steps))

    def test_steps(self) -> None:
        no_reasoning, medium, no_reasoning_model, defaults = (
            llm_probe.STEP_NO_REASONING, llm_probe.STEP_REASONING_MEDIUM,
            llm_probe.STEP_NO_REASONING_MODEL, llm_probe.STEP_DEFAULTS)
        self.assertEqual(llm_probe.probe_steps('qwen3', None), [no_reasoning, defaults])
        self.assertEqual(llm_probe.probe_steps('qwen3', True), [no_reasoning, defaults])
        self.assertEqual(llm_probe.probe_steps('llama3', False), [no_reasoning, no_reasoning_model, defaults])
        self.assertEqual(llm_probe.probe_steps('gpt-oss:20b', True), [medium, no_reasoning, defaults])
        self.assertEqual(llm_probe.probe_steps('openai/GPT-OSS-120b', None), [medium, no_reasoning, defaults])

    def test_gpt_oss_medium(self) -> None:
        client, calls = fake_client([None])
        with mock.patch.dict(llm.llms, {llm.LLMApi.Fake: client}):
            result = llm_probe.probe_model(api=llm.LLMApi.Fake, url='u', token=None, model='gpt-oss:20b')
        self.assertEqual(result.settings, {'reasoning': 'medium', 'temperature': 0.0})
        self.assertEqual(len(calls), 1)

    def test_gpt_oss_without_medium(self) -> None:
        # A provider which rejects reasoning_effort=medium still gets disabled reasoning
        client, calls = fake_client([unsupported(), None])
        with mock.patch.dict(llm.llms, {llm.LLMApi.Fake: client}):
            result = llm_probe.probe_model(api=llm.LLMApi.Fake, url='u', token=None, model='gpt-oss:20b')
        self.assertEqual(result.settings, {'reasoning': False, 'temperature': 0.0})

    def test_ollama_thinking_capability(self) -> None:
        for capabilities, expected in ((['completion'], False), (['completion', 'thinking'], True), ([], None)):
            with self.subTest(capabilities=capabilities), mock.patch.object(llm_probe, '_ollama_client') as client:
                client.return_value.show.return_value = mock.Mock(capabilities=capabilities)
                self.assertEqual(llm_probe._ollama_thinking('u', None, 'm'), expected)
        with mock.patch.object(llm_probe, '_ollama_client', side_effect=OSError):
            self.assertIsNone(llm_probe._ollama_thinking('u', None, 'm'))

    def test_total_time_limit(self) -> None:
        # The clock jumps beyond the limit after the first failing step
        clock = iter([0.0, 0.0, llm_probe.PROBE_TOTAL_TIMEOUT_SECONDS + 1])
        with mock.patch('time.monotonic', lambda: next(clock)):
            result, calls = self.probe([unsupported()] * 2)
        self.assertFalse(result.ok)
        self.assertEqual(len(calls), 1)
        self.assertIn('Time limit', result.detail or '')

    def test_step_timeout_is_limited_by_remaining_time(self) -> None:
        clock = iter([0.0, llm_probe.PROBE_TOTAL_TIMEOUT_SECONDS - 10])
        with mock.patch('time.monotonic', lambda: next(clock)):
            _, calls = self.probe([None])
        self.assertEqual(calls[0]['timeout'], 10)

    def test_fatal_error_stops(self) -> None:
        error = _openai_status_error(openai.AuthenticationError, 401, '{"error": "invalid key"}')
        result, calls = self.probe([error])
        self.assertEqual(result.error, llm_probe.UNAUTHORIZED)
        self.assertEqual(len(calls), 1)


class ClassifyErrorTestCase(unittest.TestCase):
    def test_html_404(self) -> None:
        html = '<!DOCTYPE html><html><head><title>OpenAI</title></head>' + 'x' * 5000 + '</html>'
        kind, detail = llm_probe.classify_error(_openai_status_error(openai.NotFoundError, 404, html, 'text/html'))
        self.assertEqual(kind, llm_probe.NOT_AN_API)
        self.assertNotIn('<html', detail)

    def test_plain_404(self) -> None:
        # Ollama server used with the OpenAI API type or without /v1
        error = _openai_status_error(openai.NotFoundError, 404, '404 page not found', 'text/plain')
        kind, _ = llm_probe.classify_error(error)
        self.assertEqual(kind, llm_probe.NOT_AN_API)
        kind, _ = llm_probe.classify_error(ollama.ResponseError('404 page not found', 404))
        self.assertEqual(kind, llm_probe.NOT_AN_API)

    def test_html_gateway_timeout(self) -> None:
        kind, _ = llm_probe.classify_error(ollama.ResponseError('<html><body>504 Gateway Time-out</body></html>', 504))
        self.assertEqual(kind, llm_probe.SERVER_ERROR)

    def test_model_not_found(self) -> None:
        body = '{"error": {"message": "The model `x` does not exist"}}'
        kind, _ = llm_probe.classify_error(_openai_status_error(openai.NotFoundError, 404, body))
        self.assertEqual(kind, llm_probe.MODEL_NOT_FOUND)

    def test_connection(self) -> None:
        request = httpx.Request('POST', 'https://example.invalid/v1')
        kind, _ = llm_probe.classify_error(openai.APIConnectionError(request=request))
        self.assertEqual(kind, llm_probe.UNREACHABLE)
        kind, _ = llm_probe.classify_error(ConnectionError('Failed to connect to Ollama'))
        self.assertEqual(kind, llm_probe.UNREACHABLE)

    def test_ollama(self) -> None:
        kind, _ = llm_probe.classify_error(ollama.ResponseError('model "x" not found', 404))
        self.assertEqual(kind, llm_probe.MODEL_NOT_FOUND)
        kind, _ = llm_probe.classify_error(ollama.ResponseError('"x" does not support thinking', 400))
        self.assertEqual(kind, llm_probe.UNSUPPORTED)
        kind, _ = llm_probe.classify_error(ollama.ResponseError('unauthorized', 401))
        self.assertEqual(kind, llm_probe.UNAUTHORIZED)

    def test_long_detail_is_shortened(self) -> None:
        kind, detail = llm_probe.classify_error(RuntimeError('y' * 1000))
        self.assertEqual(kind, llm_probe.FAILED)
        self.assertLess(len(detail), 400)


class ClientSettingsTestCase(unittest.TestCase):
    def openai(self, **kwargs: Any) -> Any:
        return OpenAIClient(url='https://example.com/v1', token=SecretStr('t'), model='m', proxy=None, **kwargs).chat_model

    def test_openai_reasoning(self) -> None:
        self.assertEqual(self.openai(reasoning=False).reasoning_effort, 'none')
        self.assertEqual(self.openai(reasoning='low').reasoning_effort, 'low')
        self.assertIsNone(self.openai().reasoning_effort)
        self.assertIsNone(self.openai(reasoning=True).reasoning_effort)

    def test_openai_without_token(self) -> None:
        # The pipeline passes a missing token as None, the probe as '', both have to work alike
        tokens: tuple[Any, ...] = (None, '')
        for token in tokens:
            with self.subTest(token=token), mock.patch.dict(os.environ, {'OPENAI_API_KEY': 'env-key'}):
                chat_model: Any = OpenAIClient(url='https://example.com/v1', token=token, model='m', proxy=None).chat_model
                self.assertIsNotNone(chat_model.client)
                self.assertEqual(chat_model.openai_api_key.get_secret_value(), '')

    def test_openai_temperature(self) -> None:
        self.assertEqual(self.openai().temperature, DEFAULT_TEMPERATURE)
        self.assertIsNone(self.openai(temperature=None).temperature)

    def test_ollama_temperature(self) -> None:
        def ollama_model(**kwargs: Any) -> Any:
            return OllamaClient(url='http://127.0.0.1:11434', token=None, model='m', proxy=None, **kwargs).chat_model
        self.assertEqual(ollama_model().temperature, DEFAULT_TEMPERATURE)
        self.assertIsNone(ollama_model(temperature=None).temperature)
        self.assertEqual(ollama_model(max_tokens=10).num_predict, 10)

    def test_ollama_num_ctx(self) -> None:
        def ollama_model(**kwargs: Any) -> Any:
            return OllamaClient(url='http://127.0.0.1:11434', token=None, model='m', proxy=None, **kwargs).chat_model
        self.assertEqual(ollama_model().num_ctx, DEFAULT_OLLAMA_NUM_CTX)
        self.assertEqual(ollama_model(num_ctx=16384).num_ctx, 16384)

    def test_parse_temperature(self) -> None:
        self.assertEqual(_parse_temperature(None), DEFAULT_TEMPERATURE)
        self.assertEqual(_parse_temperature(''), DEFAULT_TEMPERATURE)
        self.assertIsNone(_parse_temperature('default'))
        self.assertIsNone(_parse_temperature('None'))
        self.assertEqual(_parse_temperature('0.7'), 0.7)
        self.assertEqual(_parse_temperature('abc'), DEFAULT_TEMPERATURE)


class AnswerChatModel:
    def __init__(self, answer: str) -> None:
        self.answer = answer

    def invoke(self, _: Any) -> Any:
        return mock.Mock(content=self.answer)


class LeakedReasoningTestCase(unittest.TestCase):
    def test_long_answer_without_reasoning(self) -> None:
        calls: list[dict[str, Any]] = []

        class Client:
            def __init__(self, **kwargs: Any) -> None:
                calls.append(kwargs)
                # Like qwen3:4b: thinks in the answer when reasoning is disabled
                answer = "Okay, the user wants me to reply with OK. That's simple." if kwargs['reasoning'] is False else ''
                self.chat_model = AnswerChatModel(answer)

        with mock.patch.dict(llm.llms, {llm.LLMApi.Fake: Client}):
            result = llm_probe.probe_model(api=llm.LLMApi.Fake, url='u', token=None, model='m')
        self.assertEqual(result.settings, {'temperature': 'default'})
        self.assertEqual(len(calls), 2)


def ollama_models(*names: str) -> Any:
    return mock.Mock(models=[mock.Mock(model=n, name=n) for n in names])


class OllamaTestCase(unittest.TestCase):
    def client(self, available: tuple[str, ...] = ('qwen3.5:4b',), loaded: list[Any] | None = None,
               generate: BaseException | None = None) -> mock.Mock:
        client = mock.Mock()
        client.list.return_value = ollama_models(*available)
        client.ps.side_effect = [ollama_models(*names) for names in (loaded or [()])]
        if generate is not None:
            client.generate.side_effect = generate
        return client

    def test_not_downloaded(self) -> None:
        with mock.patch.object(llm_probe, '_ollama_client', return_value=self.client()):
            check = llm_probe.check_ollama_model(url='u', token=None, model='gemma4:31b')
        assert check.error is not None
        self.assertEqual(check.error.error, llm_probe.NOT_DOWNLOADED)

    def test_latest_tag(self) -> None:
        client = self.client(available=('llama3:latest',), loaded=[('llama3:latest',)])
        with mock.patch.object(llm_probe, '_ollama_client', return_value=client):
            check = llm_probe.check_ollama_model(url='u', token=None, model='llama3')
        self.assertIsNone(check.error)
        self.assertTrue(check.loaded)

    def test_unauthorized(self) -> None:
        client = mock.Mock()
        client.list.side_effect = ollama.ResponseError('unauthorized', 401)
        with mock.patch.object(llm_probe, '_ollama_client', return_value=client):
            check = llm_probe.check_ollama_model(url='u', token='t', model='m')
        assert check.error is not None
        self.assertEqual(check.error.error, llm_probe.UNAUTHORIZED)

    def test_load_after_gateway_timeout(self) -> None:
        client = self.client(loaded=[(), ('qwen3.5:4b',)],
                             generate=ollama.ResponseError('<html>504 Gateway Time-out</html>', 504))
        waits: list[float] = []
        with mock.patch.object(llm_probe, '_ollama_client', return_value=client), \
                mock.patch.object(llm_probe, 'OLLAMA_POLL_INTERVAL_SECONDS', 0):
            result = llm_probe.load_ollama_model(url='u', token=None, model='qwen3.5:4b', on_wait=waits.append)
        self.assertIsNone(result)
        self.assertEqual(len(waits), 1)
        self.assertEqual(client.generate.call_args.kwargs['options'], {'num_ctx': DEFAULT_OLLAMA_NUM_CTX})

    def test_load_timeout(self) -> None:
        client = self.client(loaded=[()] * 3)
        with mock.patch.object(llm_probe, '_ollama_client', return_value=client), \
                mock.patch.object(llm_probe, 'OLLAMA_POLL_INTERVAL_SECONDS', 0):
            result = llm_probe.load_ollama_model(url='u', token=None, model='qwen3.5:4b', timeout=0)
        assert result is not None
        self.assertEqual(result.error, llm_probe.LOAD_TIMEOUT)
