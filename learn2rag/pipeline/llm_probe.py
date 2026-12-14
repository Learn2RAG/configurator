'''
Probes a language model configuration before it is saved.

Tries the preferred generation settings first (no reasoning or medium reasoning
for gpt-oss, temperature 0)
and falls back to the provider defaults. Errors which can not be
fixed by other settings (unreachable URL, invalid token, unknown model) stop
the probe immediately, so the user can correct the configuration.
'''
import dataclasses
import json
import logging
import re
import time
from typing import Any, Callable

import httpx
import ollama
import openai
from langchain_core.messages import HumanMessage

from . import llm

logger = logging.getLogger(__name__)

# Temperature 0 together with reasoning makes some models loop endlessly,
# so it is only used when reasoning is disabled, cannot be disabled but works well (gpt-oss)
# or the model has no reasoning at all.
STEP_NO_REASONING = {'reasoning': False, 'temperature': 0.0}
STEP_REASONING_MEDIUM = {'reasoning': 'medium', 'temperature': 0.0}
STEP_NO_REASONING_MODEL = {'reasoning': None, 'temperature': 0.0}
STEP_DEFAULTS = {'reasoning': None, 'temperature': None}
'''None means: use the provider default'''

REASONING_MEDIUM_MODELS = ('gpt-oss',)
'''Models whose reasoning can not be disabled, but which work well with temperature 0 and medium reasoning'''


def probe_steps(model: str, thinking: bool | None) -> list[dict[str, Any]]:
    '''
    Settings to try in order.
    thinking: if the model is known to have reasoning, None if unknown
    '''
    steps: list[dict[str, Any]] = [STEP_NO_REASONING]
    if any(name in model.lower() for name in REASONING_MEDIUM_MODELS):
        # These APIs accept disabled reasoning but think anyway in a separate field,
        # which the answer length check does not see, so medium reasoning is tried first
        steps.insert(0, STEP_REASONING_MEDIUM)
    if thinking is False:
        steps.append(STEP_NO_REASONING_MODEL)
    steps.append(STEP_DEFAULTS)
    return steps

PROBE_MAX_TOKENS = 256
PROBE_TIMEOUT_SECONDS = 90.0
PROBE_TOTAL_TIMEOUT_SECONDS = 120.0
'''All probe steps together, so a slow API does not block the caller for steps * timeout'''
PROBE_PROMPT = 'Reply with the single word: OK'
MAX_ANSWER_LENGTH_WITHOUT_REASONING = 40
'''A longer answer to PROBE_PROMPT means the model ignored disabled reasoning and thinks in the answer'''

OLLAMA_CHECK_TIMEOUT_SECONDS = 15.0
OLLAMA_LOAD_TIMEOUT_SECONDS = 600.0
'''How long to wait until a model is loaded into memory'''
OLLAMA_POLL_INTERVAL_SECONDS = 3.0

# Error kinds
UNREACHABLE = 'unreachable'
UNAUTHORIZED = 'unauthorized'
NOT_AN_API = 'not_an_api'
MODEL_NOT_FOUND = 'model_not_found'
NOT_DOWNLOADED = 'not_downloaded'
'''The model is not available on the Ollama server'''
LOAD_TIMEOUT = 'load_timeout'
'''The model was not loaded into memory in time'''
SERVER_ERROR = 'server_error'
'''The API server or a gateway in front of it failed, for example with a timeout'''
UNSUPPORTED = 'unsupported'
'''The API rejected all probed settings'''
FAILED = 'failed'

_MAX_DETAIL_LENGTH = 300


@dataclasses.dataclass
class ProbeResult:
    settings: dict[str, Any] | None = None
    '''
    Model configuration entries to store, None on failure.
    "reasoning" is left out for the model default, "temperature" is "default" for the provider default.
    '''
    error: str | None = None
    '''One of the error kinds'''
    detail: str = ''
    '''A short technical description of the error'''

    @property
    def ok(self) -> bool:
        return self.error is None


def _looks_like_html(text: str) -> bool:
    return bool(re.match(r'\s*<(!doctype|html)', text, re.IGNORECASE))


def _short(text: str) -> str:
    text = ' '.join(text.split())
    return text if len(text) <= _MAX_DETAIL_LENGTH else text[:_MAX_DETAIL_LENGTH] + '…'


def _is_json(text: str) -> bool:
    try:
        return isinstance(json.loads(text), dict)
    except ValueError:
        return False


def _http_error(status: int | None, body: str, is_api_error: bool) -> tuple[str, str]:
    '''is_api_error: the body is an error reported by an API, not just by a web server'''
    is_html = _looks_like_html(body)
    detail = f'HTTP {status}: the server returned an HTML page' if is_html else _short(f'HTTP {status}: {body}')
    if status is not None and status >= 500:
        return SERVER_ERROR, detail
    if is_html:
        return NOT_AN_API, detail
    if status in (401, 403):
        return UNAUTHORIZED, detail
    if status == 404:
        # A web server answers unknown paths with a plain 404, e.g. a wrong API type or a missing /v1
        return (MODEL_NOT_FOUND if is_api_error else NOT_AN_API), detail
    if status in (400, 422):
        return UNSUPPORTED, detail
    return FAILED, detail


def classify_error(e: BaseException) -> tuple[str, str]:
    '''Returns the error kind and a short detail; UNSUPPORTED means other settings may work'''
    if isinstance(e, (openai.APIConnectionError, httpx.TransportError, ConnectionError)):
        # APITimeoutError is a subclass of APIConnectionError
        return UNREACHABLE, _short(f'{e.__class__.__name__}: {e}')
    if isinstance(e, openai.APIStatusError):
        body = e.response.text if e.response is not None else str(e)
        return _http_error(e.status_code, body or str(e), _is_json(body))
    if isinstance(e, ollama.ResponseError):
        # The Ollama client unpacks JSON errors, e.g. 'model "x" not found'
        return _http_error(e.status_code, e.error, 'model' in e.error.lower())
    if isinstance(e, openai.OpenAIError) and 'api_key' in str(e):
        return UNAUTHORIZED, _short(str(e))
    return FAILED, _short(f'{e.__class__.__name__}: {e}')


def probe_model(*, api: llm.LLMApi, url: str, token: str | None, model: str,
                num_ctx: int | None = None) -> ProbeResult:
    '''Sends a short request with each of probe_steps() until the model answers'''
    client_class: Any = llm.llms[api]
    steps = probe_steps(model, _ollama_thinking(url, token, model) if api == llm.LLMApi.Ollama else None)
    result = ProbeResult(error=UNSUPPORTED)
    deadline = time.monotonic() + PROBE_TOTAL_TIMEOUT_SECONDS
    for step in steps:
        remaining = deadline - time.monotonic()
        if remaining < 1:
            result = ProbeResult(
                error=result.error, detail=_short(f'Time limit of {PROBE_TOTAL_TIMEOUT_SECONDS:.0f}s reached. {result.detail or ""}'))
            logger.info('Probe of %s (%s) stopped: %s', model, api, result.detail)
            break
        try:
            chat_model = client_class(
                url=url, token=token, model=model, proxy=None, num_ctx=num_ctx,
                max_tokens=PROBE_MAX_TOKENS, timeout=min(PROBE_TIMEOUT_SECONDS, remaining), **step,
            ).chat_model
            answer = chat_model.invoke([HumanMessage(PROBE_PROMPT)]).content
        except Exception as e:
            kind, detail = classify_error(e)
            logger.info('Probe of %s (%s) with %s failed: %s', model, api, step, detail)
            result = ProbeResult(error=kind, detail=detail)
            if kind != UNSUPPORTED:
                return result
            continue
        if step['reasoning'] is False and isinstance(answer, str) \
                and len(answer.strip()) > MAX_ANSWER_LENGTH_WITHOUT_REASONING:
            # The reasoning would be shown to users as a part of the answer
            detail = _short(f'Reasoning could not be disabled, the answer was: {answer}')
            logger.info('Probe of %s (%s) with %s failed: %s', model, api, step, detail)
            result = ProbeResult(error=UNSUPPORTED, detail=detail)
            continue
        logger.info('Probe of %s (%s) succeeded with %s', model, api, step)
        settings: dict[str, Any] = {
            'temperature': 'default' if step['temperature'] is None else step['temperature'],
        }
        if step['reasoning'] is not None:
            settings['reasoning'] = step['reasoning']
        return ProbeResult(settings=settings)
    return result


def _ollama_thinking(url: str, token: str | None, model: str) -> bool | None:
    '''If the Ollama model has reasoning, None if unknown'''
    try:
        capabilities = _ollama_client(url, token, OLLAMA_CHECK_TIMEOUT_SECONDS).show(model).capabilities
    except Exception as e:
        logger.info('Could not read the capabilities of %s: %s', model, e)
        return None
    return 'thinking' in capabilities if capabilities else None


def _ollama_client(url: str, token: str | None, timeout: float) -> ollama.Client:
    return ollama.Client(
        host=url,
        headers={'Authorization': f'Bearer {token}'} if token else {},
        timeout=timeout,
    )


def _ollama_names(model: str) -> set[str]:
    return {model, f'{model}:latest'} if ':' not in model else {model}


def _ollama_is_loaded(client: ollama.Client, model: str) -> bool:
    names = _ollama_names(model)
    return any(m.model in names or m.name in names for m in client.ps().models)


@dataclasses.dataclass
class OllamaCheck:
    error: ProbeResult | None = None
    loaded: bool = False


def check_ollama_model(*, url: str, token: str | None, model: str) -> OllamaCheck:
    '''Quickly checks if the model is available on the server and already loaded into memory'''
    client = _ollama_client(url, token, OLLAMA_CHECK_TIMEOUT_SECONDS)
    try:
        names = _ollama_names(model)
        if not any(m.model in names for m in client.list().models):
            return OllamaCheck(error=ProbeResult(error=NOT_DOWNLOADED, detail=model))
        return OllamaCheck(loaded=_ollama_is_loaded(client, model))
    except Exception as e:
        kind, detail = classify_error(e)
        logger.info('Check of %s on %s failed: %s', model, url, detail)
        return OllamaCheck(error=ProbeResult(error=kind, detail=detail))


def ollama_num_ctx(*, url: str, token: str | None, model: str) -> int:
    '''
    The default context for a model without a configured num_ctx:
    the context of the model, but at most llm.DEFAULT_OLLAMA_NUM_CTX
    '''
    try:
        info = _ollama_client(url, token, OLLAMA_CHECK_TIMEOUT_SECONDS).show(model).modelinfo or {}
        lengths = [int(v) for k, v in info.items() if k.endswith('.context_length') and isinstance(v, int)]
    except Exception as e:
        logger.info('Could not read the context length of %s: %s', model, e)
        lengths = []
    return min(lengths[0], llm.DEFAULT_OLLAMA_NUM_CTX) if lengths else llm.DEFAULT_OLLAMA_NUM_CTX


def load_ollama_model(*, url: str, token: str | None, model: str, num_ctx: int | None = None,
                      timeout: float = OLLAMA_LOAD_TIMEOUT_SECONDS,
                      on_wait: Callable[[float], None] = lambda _: None) -> ProbeResult | None:
    '''
    Loads the model into memory and waits until it is loaded.
    Returns None on success. A gateway in front of Ollama may give up early,
    Ollama keeps loading anyway, so the loading state is polled.
    '''
    started = time.monotonic()
    try:
        _ollama_client(url, token, timeout).generate(
            # The same context size as the pipeline, otherwise Ollama loads the model again later
            model=model, options={'num_ctx': num_ctx if num_ctx is not None else llm.DEFAULT_OLLAMA_NUM_CTX})
    except Exception as e:
        kind, detail = classify_error(e)
        if kind not in (SERVER_ERROR, UNREACHABLE):
            return ProbeResult(error=kind, detail=detail)
        logger.info('Loading request for %s ended early, polling: %s', model, detail)
    client = _ollama_client(url, token, OLLAMA_CHECK_TIMEOUT_SECONDS)
    while True:
        elapsed = time.monotonic() - started
        try:
            if _ollama_is_loaded(client, model):
                logger.info('Model %s is loaded after %.0fs', model, elapsed)
                return None
        except Exception as e:
            logger.info('Polling the loading state of %s failed: %s', model, e)
        if elapsed >= timeout:
            return ProbeResult(error=LOAD_TIMEOUT, detail=f'{model}: {elapsed:.0f}s')
        on_wait(elapsed)
        time.sleep(OLLAMA_POLL_INTERVAL_SECONDS)
