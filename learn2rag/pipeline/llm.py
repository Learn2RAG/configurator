import logging
import os
import threading
import httpx
from abc import abstractmethod
from enum import Enum

import ollama
from pydantic import SecretStr
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from openai import OpenAI
from typing import Any, ClassVar
from openai import AsyncOpenAI
from ragas.llms import llm_factory

logger = logging.getLogger(__name__)


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        logger.warning("Invalid float for %s=%r. Falling back to %s.", name, value, default)
        return default


def _ollama_timeout() -> httpx.Timeout:
    timeout_s = max(1.0, _env_float("L2R_OLLAMA_TIMEOUT_SECONDS", 90.0))
    connect_s = min(10.0, timeout_s)
    write_s = min(30.0, timeout_s)
    pool_s = min(10.0, timeout_s)
    return httpx.Timeout(timeout=timeout_s, connect=connect_s, read=timeout_s, write=write_s, pool=pool_s)


class LLMApi(Enum):
    OpenAI = 'ChatOpenAI'
    Ollama = 'ChatOllama'
    Fake = 'ChatFake'


class LLMClient():
    ID: LLMApi
    '''A key stored in user data, must not be changed'''

    LABEL: str | None
    '''
    A display label for the interface.
    If None, the option would be excluded from the interface.
    '''

    chat_model: BaseChatModel

    @staticmethod
    @abstractmethod
    def models(url: str, token: str) -> dict[str, str]:
        pass


llms: dict[LLMApi, type[LLMClient]] = {}
'''A dict holding supported LLM client classes'''


def llm_client(cls: type[LLMClient]) -> type[LLMClient]:
    llms[cls.ID] = cls; return cls


def mask_secret(value: str | SecretStr | None) -> str:
    '''For logs and UI: only the end of a long secret stays visible, short secrets are hidden completely'''
    secret = value.get_secret_value() if isinstance(value, SecretStr) else (value or '')
    if not secret:
        return ''
    return '…' + secret[-4:] if len(secret) >= 12 else '***'


DEFAULT_TEMPERATURE = 0.0
'''Used when a model has no probed temperature: deterministic answers work best for demos'''

DEFAULT_OLLAMA_NUM_CTX = 65536
'''
Used when a model has no num_ctx. Otherwise Ollama may choose the full context of the model
(e.g. 262144 tokens for qwen3), which occupies a whole GPU and leaves no memory for embeddings.
'''


# First @llm_client would be the default in UI when adding an external model
@llm_client
class OpenAIClient(LLMClient):
    '''A LLM client based on OpenAI API'''
    ID = LLMApi.OpenAI
    LABEL = 'OpenAI'

    def __init__(self, *, url: str, token: SecretStr, model: str, proxy: str | None,
                 reasoning: bool | str | None = None, temperature: float | None = DEFAULT_TEMPERATURE,
                 max_tokens: int | None = None, timeout: float | None = None, **_: Any) -> None:
        # None means: use the provider default
        extra: dict[str, Any] = {}
        if reasoning is False:
            extra['reasoning_effort'] = 'none'
        elif isinstance(reasoning, str):
            extra['reasoning_effort'] = reasoning
        if temperature is not None:
            extra['temperature'] = temperature
        if max_tokens is not None:
            extra['max_tokens'] = max_tokens
        if timeout is not None:
            extra['timeout'] = timeout
            extra['max_retries'] = 0
        self.chat_model = ChatOpenAI(
            model=model,
            base_url=url,
            # Servers without authentication need an empty key, None would make
            # the client fail or fall back to the OPENAI_API_KEY environment variable
            api_key=token or SecretStr(''),
            **extra,
        )

    @staticmethod
    def models(url: str, token: str) -> dict[str, str]:
        client = OpenAI(
            api_key=token,
            base_url=url,
            max_retries=0,
        )
        return {model.id: str(model) for model in client.models.list()}


@llm_client
class OllamaClient(LLMClient):
    '''A LLM client based on Ollama API'''
    ID = LLMApi.Ollama
    LABEL = 'Ollama'

    def __init__(self, *, url: str, token: str | None, model: str, proxy: str | None,
                 reasoning: bool | str | None = None, num_ctx: int | None = None,
                 temperature: float | None = DEFAULT_TEMPERATURE,
                 max_tokens: int | None = None, timeout: float | None = None, **_: Any) -> None:
        # None means: use the model/Ollama default
        extra: dict[str, Any] = {}
        if reasoning is not None:
            extra['reasoning'] = reasoning
        extra['num_ctx'] = num_ctx if num_ctx is not None else DEFAULT_OLLAMA_NUM_CTX
        if temperature is not None:
            extra['temperature'] = temperature
        if max_tokens is not None:
            extra['num_predict'] = max_tokens
        self.chat_model = ChatOllama(
            model=model,
            base_url=url,
            **extra,
            client_kwargs={
                'headers': {'Authorization': f'Bearer {token}'} if token else {},
                'proxy': proxy,
                'timeout': httpx.Timeout(timeout) if timeout is not None else _ollama_timeout(),
            },
        )

    @staticmethod
    def models(url: str, token: str) -> dict[str, str]:
        client = ollama.Client(
            host=url,
            headers={'Authorization': f'Bearer {token}'} if token != '' else {},
        )
        return {model.model: str(model) for model in client.list().models if model.model is not None}


class TestFakeChatModel(BaseChatModel):
    '''
    A mock BaseChatModel implementation.
    Responds with the full content of the system prompt.
    '''
    hint: ClassVar[str] = 'This is an internal model used for testing only.'

    @property
    def _llm_type(self) -> str: return 'test_fake_chat_model'

    def _generate(
            self,
            messages: list[BaseMessage],
            stop: list[str] | None = None,
            run_manager: Any = None,
            **kwargs: Any
    ) -> ChatResult:
        assert isinstance(messages[0], SystemMessage)
        content = f'{self.hint} {messages[0].content}'
        return ChatResult(
            generations=[
                ChatGeneration(message=AIMessage(content=content)),
            ],
        )


@llm_client
class FakeClient(LLMClient):
    '''A mock LLM client to use only in tests'''
    ID = LLMApi.Fake
    LABEL = None

    def __init__(self, *, url: str, token: str | None, model: str, proxy: str | None, **_: Any) -> None:
        self.chat_model = TestFakeChatModel()


def _parse_reasoning(value: str | None) -> bool | str | None:
    '''"true"/"false" -> bool, "low"/"medium"/"high" -> str, empty/"none"/invalid -> None (model default)'''
    if not value or value.lower() == 'none':
        return None
    v = value.lower()
    if v in ('true', 'false'):
        return v == 'true'
    if v in ('low', 'medium', 'high'):
        return v
    logger.warning('Invalid LLM_API_REASONING=%r. Using the model default.', value)
    return None


def _parse_temperature(value: str | None) -> float | None:
    '''empty -> DEFAULT_TEMPERATURE, "default" -> None (provider default), number -> float'''
    if not value:
        return DEFAULT_TEMPERATURE
    if value.lower() in ('default', 'none'):
        return None
    try:
        return float(value)
    except ValueError:
        logger.warning('Invalid LLM_API_TEMPERATURE=%r. Using %s.', value, DEFAULT_TEMPERATURE)
        return DEFAULT_TEMPERATURE


def create_chat_model(*, api: LLMApi, url: str, token: str | None, model: str, proxy: str | None, reasoning: str | None, num_ctx: int | None,
                      temperature: float | None = DEFAULT_TEMPERATURE) -> BaseChatModel:
    '''Returns an instance of LLM client'''
    llm_kwargs: dict[str, Any] = {
        'url': url,
        'token': token,
        'model': model,
        'proxy': proxy,
        'reasoning': _parse_reasoning(reasoning),
        'num_ctx': num_ctx,
        'temperature': temperature,
    }
    logger.debug('Using LLM args: %s', {**llm_kwargs, 'token': mask_secret(llm_kwargs['token'])})
    return llms[api](**llm_kwargs).chat_model


def create_chat_model_from_env() -> BaseChatModel:
    return create_chat_model(
        api=LLMApi(os.environ['LLM_API_TYPE']),
        url=os.environ['LLM_API_URL'],
        token=os.environ.get('LLM_API_TOKEN') or None,
        model=os.environ['LLM_API_MODEL'],
        proxy=os.environ.get('LLM_API_PROXY') or None,
        reasoning=os.environ.get('LLM_API_REASONING') or None,
        num_ctx=int(os.environ['LLM_API_NUM_CTX']) if 'LLM_API_NUM_CTX' in os.environ and os.environ['LLM_API_NUM_CTX'] != '' else None,
        temperature=_parse_temperature(os.environ.get('LLM_API_TEMPERATURE')),
    )


def ragas_llm_from_env() -> Any:     #ragas.metrics.collections doesn't support LangchainLLMWrapper (deprecated)
    llm_id = os.environ.get('LLM_API_TYPE', OpenAIClient.ID.value)

    if llm_id == FakeClient.ID.value:
        return None
    url = os.environ.get('LLM_API_URL')
    token = os.environ.get('LLM_API_TOKEN') or None
    model = os.environ.get('LLM_API_MODEL')

    if url is None or model is None:
        raise ValueError("LLM_API_URL and LLM_API_MODEL must be configured.")

    if llm_id == OllamaClient.ID.value:
        url = f"{url.rstrip('/')}/v1"
        token = token or 'ollama'

    client = AsyncOpenAI(
        base_url = url,
        api_key = token,
    )

    return llm_factory(
        model,
        client=client,
    )
