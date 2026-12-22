from collections import defaultdict
from typing import Any, Dict, List, Mapping, Sequence, Set, Tuple
import logging

from qdrant_client.http.models import QueryResponse, ScoredPoint

from learn2rag.pipeline.authorization_filter import AuthorizationFilter
from .authorization_drupal import DrupalAuthorizationFilter
from learn2rag.pipeline.authorization_sharepoint import SharepointAuthorizationFilter
from learn2rag.pipeline.config import importer_config

logger = logging.getLogger(__name__)


class NoAuthorizationFilter(AuthorizationFilter):
    """Authorization filter that allows access to all documents."""

    async def filter_documents(self, user_auth: Any, documents: Mapping[str, Any]) -> Set[str]:
        """
        Return all document IDs without filtering.

        Args:
            user: the user identifier (ignored)
            document_ids: List of document IDs to filter

        Returns:
            All document IDs unchanged
        """
        return set(documents.keys())


class DenyAllAuthorizationFilter(AuthorizationFilter):
    'Authorization filter that denies access to any documents.'
    async def filter_documents(self, user_auth: Any, documents: Mapping[str, Any]) -> set[str]:
        return set()


def _create_authorization_filter(entry: Dict[str, str]) -> AuthorizationFilter:
    user_auth_type = entry.get('user_auth_type')
    if user_auth_type == 'none':
        return NoAuthorizationFilter()

    loader_type = entry.get("loader_type")

    if loader_type == 'DrupalLoader':
        return DrupalAuthorizationFilter(
            loader_id=entry['loader_id'],
            base_url=entry['base_url'],
        )

    if loader_type == "SharepointLoader":
        for elem in ('loader_id', 'client_id', 'client_secret', 'tenant_id', 'site_id', 'document_library_id'):
            if elem not in entry:
                raise RuntimeError(f'Key {elem} is required for SharepointLoader')

        return SharepointAuthorizationFilter( 
            loader_id=entry["loader_id"],
            client_id=entry["client_id"],
            client_secret=entry["client_secret"],
            tenant_id=entry["tenant_id"],
            site_id=entry["site_id"],
            document_library_id=entry["document_library_id"]
        )

    logger.error('Misconfigured source %s with user_auth_type = %s; all access to this source is denied', loader_type, user_auth_type)
    return DenyAllAuthorizationFilter()


_filters: Dict[str, AuthorizationFilter] = {}
_configuredLoaders: List[Dict[str, str]] = importer_config.get("loaders")


def _get_authorization_filter(loader_id: str) -> AuthorizationFilter:
    # Return an existing filter if already created
    if loader_id in _filters:
        return _filters[loader_id]

    loader_config = next(
        (loader for loader in _configuredLoaders if loader.get("loader_id") == loader_id),
        None,
    )

    # If loader not found, raise exception
    if loader_config is None:
        raise ValueError(f"Loader configuration not found for loader_id: {loader_id}")

    # Create and cache the filter
    _filters[loader_id] = _create_authorization_filter(loader_config)
    return _filters[loader_id]


async def _get_loader_id(point: ScoredPoint) -> str:
    if not point.payload:
        return 'unknown'
    return str(point.payload.get('loader_id', 'unknown'))


DOC_ID_FIELDS = ("document_id", "source", "node_id")


def get_doc_id_field(point: ScoredPoint) -> Tuple[str, Any]:
    """Return the payload field the document ID of a point comes from and its stored value.

    The field is the first of `DOC_ID_FIELDS` with a non-empty value, or `"id"` with the
    Qdrant point ID. `_get_doc_id` and the exclusion filter of the search both rely on it.
    """
    # Different loaders inject different metadata keys for their primary identifier.
    # We must return a strictly unique ID per document. If multiple documents return an
    # empty string, they overwrite each other in the authorization dictionary, causing a
    # critical security bypass where one public document authorizes restricted documents.
    if point.payload:
        for field in DOC_ID_FIELDS:
            value = point.payload.get(field)
            if value:
                return field, value

    # Ultimate fallback: use the guaranteed unique Qdrant point ID if there is no payload
    # or no metadata key matches
    return "id", point.id


async def _get_doc_id(point: ScoredPoint) -> str:
    """This must return the unique document/URL identifier to prevent overwrite bugs."""
    return str(get_doc_id_field(point)[1])


async def filter_authorized(user_auths: Mapping[str, Any], search_results: QueryResponse) -> List[ScoredPoint]:
    by_loader = defaultdict(list)
    for point in search_results.points:
        if point.payload:
            loader_id = await _get_loader_id(point)
            by_loader[loader_id].append(point)

    authorized_ids = {}
    for loader in by_loader:
        auth_filter = _get_authorization_filter(loader)
        authorized_ids[loader] = await auth_filter.filter_documents(user_auths.get(loader), {await _get_doc_id(point): point.payload for point in by_loader[loader]})
    authorized_points = [point for point in search_results.points if
                         authorized_ids[await _get_loader_id(point)].__contains__(await _get_doc_id(point))]
    logger.debug('Authorization filter accepted %s documents out of %s', len(authorized_points), len(search_results.points))
    return authorized_points


async def filter_authorized_cached(
        user_auths: Mapping[str, Any],
        points: Sequence[ScoredPoint],
        checked: Dict[Tuple[str, str], bool],
) -> List[ScoredPoint]:
    """Return the authorized points in their given order, checking each document at most once.

    ``checked`` maps ``(loader_id, doc_id)`` to the authorization result and is shared across
    calls within one request. Only documents not yet in ``checked`` are sent to the filters;
    the results are written back. Points without payload and documents whose filter fails
    count as not authorized; configuration errors are raised.
    """
    by_loader: Dict[str, Dict[str, Any]] = defaultdict(dict)
    for point in points:
        if not point.payload:
            continue
        loader_id = await _get_loader_id(point)
        doc_id = await _get_doc_id(point)
        if (loader_id, doc_id) not in checked:
            by_loader[loader_id][doc_id] = point.payload

    for loader_id, documents in by_loader.items():
        # Configuration errors (unknown loader_id, missing keys) propagate like in filter_authorized
        auth_filter = _get_authorization_filter(loader_id)
        try:
            authorized_ids = await auth_filter.filter_documents(user_auths.get(loader_id), documents)
        except Exception:
            logger.exception('Authorization filter failed for loader %s, treating %s documents as not authorized',
                             loader_id, len(documents))
            authorized_ids = set()
        for doc_id in documents:
            checked[(loader_id, doc_id)] = doc_id in authorized_ids

    authorized_points = [
        point for point in points
        if point.payload and checked.get((await _get_loader_id(point), await _get_doc_id(point)), False)
    ]
    logger.debug('Authorization filter accepted %s points out of %s (%s documents newly checked)',
                 len(authorized_points), len(points), sum(len(docs) for docs in by_loader.values()))
    return authorized_points
