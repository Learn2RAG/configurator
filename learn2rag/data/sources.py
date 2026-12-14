from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Literal, Self, Union
import glob
import itertools

from pydantic import (
    BaseModel,
    BeforeValidator,
    Discriminator,
    Field,
    ModelWrapValidatorHandler,
    PositiveInt,
    StringConstraints,
    Tag,
    TypeAdapter,
    model_validator,
)
from pydantic.networks import AnyHttpUrl
import platformdirs
import requests


from .utils import handle_multidict, remove_empty_items, split_to_list


def check_url(url: AnyHttpUrl) -> dict[str, Any]:
    try:
        requests.get(str(url)).raise_for_status()
        return {'ok': True}
    except requests.exceptions.HTTPError as e:
        return {'ok': False, 'message': e}
    except requests.exceptions.RequestException as e:
        return {'ok': False, 'message': e}


class DataSourceType(str, Enum):
    Local = 'local'
    Web = 'web'
    Drupal = 'drupal'
    MediaWiki = 'mediawiki'
    Sharepoint = 'sharepoint'
    Jira = 'jira'


class DataSourceAuthType(str, Enum):
    NoAuth = 'none'
    Basic = 'basic'
    Token = 'token'
    OAuth = 'oauth'


class DataSourceInput(BaseModel):
    label: Annotated[str, StringConstraints(strip_whitespace=True)] = ''
    failure_threshold: int | None = 5
    _handle_multidict = model_validator(mode='before')(handle_multidict)

    def check(self) -> dict[str, Any]:
        raise NotImplementedError


class LocalSourceInput(DataSourceInput):
    type: Literal[DataSourceType.Local]
    path: Annotated[Path, BeforeValidator(str.strip)]
    _raw_path: str

    @model_validator(mode='wrap')
    @classmethod
    def save_raw_path(cls, data: Any, handler: ModelWrapValidatorHandler[Self]) -> Self:
        self = handler(data)
        if isinstance(data, Mapping) and 'path' in data:
            self._raw_path = data['path']
        return self

    @model_validator(mode='after')
    def set_label(self) -> Self:
        if self.label == '':
            self.label = str(self.path)
        return self

    def check(self) -> dict[str, Any]:
        suggested_paths = [
            platformdirs.user_documents_dir(),
            platformdirs.user_downloads_dir(),
        ]
        suggested_paths = [p for p in suggested_paths if Path(p).is_dir()]
        try:
            paths = list(itertools.islice(glob.iglob(glob.escape(self._raw_path) + '*', root_dir='/'), None, 20))
            paths = sorted(set(suggested_paths + paths))
            return {
                'ok': True,
                'paths': paths,
                'exists': Path(self.path).exists(),
            }
        except Exception as e:
            return {
                'ok': False,
                'message': e,
            }


class WebSourceInput(DataSourceInput):
    type: Literal[DataSourceType.Web]
    url: AnyHttpUrl
    depth: Annotated[int, Field(ge=-1)] = -1

    @model_validator(mode='after')
    def set_label(self) -> Self:
        if self.label == '':
            self.label = str(self.url)
        return self

    def check(self) -> dict[str, Any]:
        return check_url(self.url)


# Whether chat users log in so that they only get content they may access
UserAuthType = Literal['none', 'oauth']


class DrupalSourceInput(DataSourceInput):
    type: Literal[DataSourceType.Drupal]
    base_url: AnyHttpUrl
    content_types: Annotated[list[str], Field(min_length=1), BeforeValidator(split_to_list)]
    auth_type: DataSourceAuthType
    username: Annotated[str, StringConstraints(strip_whitespace=True)] = ''
    password: Annotated[str, StringConstraints(strip_whitespace=True)] = ''
    token: Annotated[str, StringConstraints(strip_whitespace=True)] = ''
    oauth_import_scope: Annotated[str, StringConstraints(strip_whitespace=True)] = ''
    oauth_client_id: Annotated[str, StringConstraints(strip_whitespace=True)] = ''
    oauth_client_secret: Annotated[str, StringConstraints(strip_whitespace=True)] = ''
    oauth_authorize_url: AnyHttpUrl | Literal[''] = ''
    oauth_access_token_url: AnyHttpUrl | Literal[''] = ''
    user_auth_type: UserAuthType = 'none'

    @model_validator(mode='after')
    def set_label(self) -> Self:
        if self.label == '':
            self.label = str(self.base_url)
        return self

    def check(self) -> dict[str, Any]:
        return check_url(self.base_url)


class MediaWikiSourceInput(DataSourceInput):
    type: Literal[DataSourceType.MediaWiki]
    base_url: AnyHttpUrl
    auth_type: DataSourceAuthType
    username: Annotated[str, StringConstraints(strip_whitespace=True)] = ''
    password: Annotated[str, StringConstraints(strip_whitespace=True)] = ''
    token: Annotated[str, StringConstraints(strip_whitespace=True)] = ''

    @model_validator(mode='after')
    def set_label(self) -> Self:
        if self.label == '':
            self.label = str(self.base_url)
        return self

    def check(self) -> dict[str, Any]:
        return check_url(self.base_url)


class SharepointSourceInput(DataSourceInput):
    type: Literal[DataSourceType.Sharepoint]
    client_id: Annotated[str, StringConstraints(strip_whitespace=True)] = ''
    client_secret: Annotated[str, StringConstraints(strip_whitespace=True)] = ''
    tenant_id: Annotated[str, StringConstraints(strip_whitespace=True)] = ''
    document_library_id: Annotated[str, StringConstraints(strip_whitespace=True)] = ''
    folder_path: Annotated[str, StringConstraints(strip_whitespace=True)] = ''
    folder_id: Annotated[str, StringConstraints(strip_whitespace=True)] = ''
    site_id: Annotated[str, StringConstraints(strip_whitespace=True)] = ''
    object_ids: Annotated[list[Annotated[str, StringConstraints(strip_whitespace=True)]], BeforeValidator(remove_empty_items)]
    recursive: bool = False
    auth_with_token: bool = False
    reset_token: bool = False
    user_auth_type: UserAuthType = 'none'


class JiraSourceInput(DataSourceInput):
    type: Literal[DataSourceType.Jira]
    base_url: AnyHttpUrl
    projects: Annotated[list[Annotated[str, StringConstraints(strip_whitespace=True)]], Field(min_length=1), BeforeValidator(split_to_list)]
    issue_types: Annotated[list[Annotated[str, StringConstraints(strip_whitespace=True)]], Field(min_length=1), BeforeValidator(split_to_list)]
    auth_type: DataSourceAuthType
    username: Annotated[str, StringConstraints(strip_whitespace=True)] = ''
    password: Annotated[str, StringConstraints(strip_whitespace=True)] = ''
    token: Annotated[str, StringConstraints(strip_whitespace=True)] = ''
    include_comments: bool
    page_size: PositiveInt | Literal[''] = ''
    jql: str = ''


DataSourceInputUnion = Union[  # noqa: UP007
    Annotated[LocalSourceInput, Tag('local')],
    Annotated[WebSourceInput, Tag('web')],
    Annotated[DrupalSourceInput, Tag('drupal')],
    Annotated[MediaWikiSourceInput, Tag('mediawiki')],
    Annotated[SharepointSourceInput, Tag('sharepoint')],
    Annotated[JiraSourceInput, Tag('jira')],
]


DataSourceInputAdapter: TypeAdapter[Any] = TypeAdapter(
    Annotated[DataSourceInputUnion, Discriminator(
        lambda value: value.get('type') if isinstance(value, dict) else getattr(value, 'type', None)
    )]
)
