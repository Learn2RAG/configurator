from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    Field,
    PositiveFloat,
    StringConstraints,
    model_validator,
)
from pydantic.networks import AnyHttpUrl

from .utils import handle_multidict, remove_empty_items


class PipelineInput(BaseModel):
    label: Annotated[str, StringConstraints(strip_whitespace=True)] = ''
    storage_path: Annotated[Path, BeforeValidator(str.strip)]
    language_model: str
    sources: list[str]
    import_schedule_interval_hours: PositiveFloat
    chat_proxy_url: AnyHttpUrl | Literal[''] = ''
    ports: Annotated[list[Annotated[int, Field(ge=1, le=65535)]], BeforeValidator(remove_empty_items)] = []
    _handle_multidict = model_validator(mode='before')(handle_multidict)
