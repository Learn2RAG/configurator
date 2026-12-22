from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    StringConstraints,
    ValidationInfo,
    model_validator,
)
from pydantic.networks import AnyHttpUrl

from .utils import handle_multidict
from ..pipeline import llm


class LanguageModelInput(BaseModel):
    api: llm.LLMApi
    label: Annotated[str, StringConstraints(strip_whitespace=True)] = ''
    model: Annotated[str, StringConstraints(strip_whitespace=True)]
    token: Annotated[str, StringConstraints(strip_whitespace=True)] | Literal[''] = ''
    url: AnyHttpUrl | Literal[''] = ''
    _handle_multidict = model_validator(mode='before')(handle_multidict)

    @model_validator(mode='after')
    def set_label(self) -> Self:
        if self.label == '':
            self.label = self.model
        return self

    @model_validator(mode='after')
    def set_local_llm_url(self, info: ValidationInfo) -> Self:
        if self.url == '':
            if self.api == llm.LLMApi.Ollama:
                self.url = (info.context or {})['local_llm_url']
            else:
                raise ValueError('URL is missing')
        return self
