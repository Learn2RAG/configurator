from enum import Enum
from typing import Annotated, Any, Literal, Union

from pydantic import (
    BaseModel,
    BeforeValidator,
    DirectoryPath,
    Discriminator,
    Field,
    FilePath,
    PositiveInt,
    StringConstraints,
    Tag,
    TypeAdapter,
    model_validator,
)
from pydantic.networks import AnyHttpUrl


from .utils import handle_multidict, remove_empty_items, split_to_list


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


class LocalSourceInput(DataSourceInput):
    type: Literal[DataSourceType.Local]
    path: Annotated[FilePath | DirectoryPath, BeforeValidator(str.strip)]


class WebSourceInput(DataSourceInput):
    type: Literal[DataSourceType.Web]
    url: AnyHttpUrl
    depth: Annotated[int, Field(ge=-1)] = -1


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


class MediaWikiSourceInput(DataSourceInput):
    type: Literal[DataSourceType.MediaWiki]
    base_url: AnyHttpUrl
    auth_type: DataSourceAuthType
    username: Annotated[str, StringConstraints(strip_whitespace=True)] = ''
    password: Annotated[str, StringConstraints(strip_whitespace=True)] = ''
    token: Annotated[str, StringConstraints(strip_whitespace=True)] = ''


class SharepointSourceInput(DataSourceInput):
    type: Literal[DataSourceType.Sharepoint]
    client_id: Annotated[str, StringConstraints(strip_whitespace=True)] = ''
    client_secret: Annotated[str, StringConstraints(strip_whitespace=True)] = ''
    tenant_id: Annotated[str, StringConstraints(strip_whitespace=True)] = ''
    document_library_id: Annotated[str, StringConstraints(strip_whitespace=True)] = ''
    object_ids: Annotated[list[Annotated[str, StringConstraints(strip_whitespace=True)]], BeforeValidator(remove_empty_items)]
    recursive: bool = False
    auth_with_token: bool = False
    reset_token: bool = False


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


DataSourceInputAdapter: TypeAdapter[Any] = TypeAdapter(
    Annotated[Union[  # noqa: UP007
        Annotated[LocalSourceInput, Tag('local')],
        Annotated[WebSourceInput, Tag('web')],
        Annotated[DrupalSourceInput, Tag('drupal')],
        Annotated[MediaWikiSourceInput, Tag('mediawiki')],
        Annotated[SharepointSourceInput, Tag('sharepoint')],
        Annotated[JiraSourceInput, Tag('jira')],
    ], Discriminator(
        lambda value: value.get('type') if isinstance(value, dict) else getattr(value, 'type', None)
    )]
)
