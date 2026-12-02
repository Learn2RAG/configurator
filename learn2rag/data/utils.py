from typing import Annotated, Any, get_args, get_origin

from pydantic import BaseModel
from werkzeug.datastructures import MultiDict


def is_type_list(t: type[Any] | None) -> bool:
    if t is list: return True
    origin = get_origin(t)
    if origin is list: return True
    if get_origin(t) is Annotated: return is_type_list(get_args(t)[0])
    return False


def is_field_list(cls: type[BaseModel], field_name: str) -> bool:
    if field_name not in cls.model_fields: return False
    return is_type_list(cls.model_fields[field_name].annotation)


def handle_multidict(cls: Any, data: Any) -> Any:
    if isinstance(data, MultiDict):
        return {
            name: data.getlist(name) if is_field_list(cls, name) else data[name] for name in data
        }
    return data


def remove_empty_items(value: Any) -> Any:
    if isinstance(value, list):
        return (item for item in value if item != '')
    return value


def split_to_list(value: Any) -> Any:
    if isinstance(value, list) and len(value) == 1:
        value = list(map(str.strip, value[0].split(',')))
    return value
