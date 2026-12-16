"""
process_loaders.py

Description:
This module processes configuration entries and delegates loading to specific loader functions.

Author: Kyrill Meyer
Institution: IFDT
Version: 0.0.13
Creation Date: June 10, 2025
Last Modified: December 16, 2026
"""

import hashlib
import logging
import os
from typing import Collection, Dict, List, Any, TYPE_CHECKING, Optional, Set, Tuple
if TYPE_CHECKING:
    from learn2rag.importer.utils.import_state import ImportState
    from learn2rag.importer.utils.progress import ImportProgress
from learn2rag.importer.utils.import_state import RunStats
from learn2rag.pipeline.ingestion import index
from learn2rag.pipeline.store import get_documents, delete_documents, delete_collection, update_documents
from ..config.config_constants import DEFAULT_FAILURE_THRESHOLD
from ..globals import stop_loading
from langchain_core.documents import Document
from .directory_loader import load_from_directory, is_directory_readable
from .errors import LoaderAccessError
from .csv_loader import load_from_csv
from .html_loader import load_html_content
from .sharepoint_loader import load_from_sharepoint, get_all_sharepoint_document_ids
from .drupal_loader import load_from_drupal, get_all_drupal_document_ids
from .jira_loader import load_from_jira, get_all_jira_document_ids
from .mediawiki_loader import (
    load_from_mediawiki,
    get_all_mediawiki_document_ids,
    MediaWikiSourceUnavailable,
)

#
# initialize logger
logger = logging.getLogger("Learn2RAGImporter")


class _LoaderSkipped(Exception):
    """Ends a loader run without store changes and without counting it as a failure."""


def _purge_if_threshold_exceeded(
    loader_id: str,
    entry: Dict[str, Any],
    import_state: "ImportState",
    user_config: Optional[Dict[str, Any]],
    opt_config: Optional[Dict[str, Any]],
    progress: Optional["ImportProgress"] = None,
    error: Optional[BaseException] = None,
) -> None:
    """Delete all indexed documents for a loader once its failure threshold is reached.

    Only consecutive source access errors count towards the threshold.

    Documents are only purged if the failure that triggered this check is a
    ``LoaderAccessError`` (source unavailable) and, for local file sources, the
    path really is no longer accessible. Any other error (processing failures,
    broken console streams, ...) never deletes data.
    """
    threshold = int(entry.get("failure_threshold", DEFAULT_FAILURE_THRESHOLD))
    failures = import_state.get_consecutive_access_failures(loader_id)
    if failures < threshold:
        return
    if error is not None and not isinstance(error, LoaderAccessError):
        logger.warning(
            f"Loader '{loader_id}' reached failure threshold ({failures}/{threshold}), but the last "
            f"error is not a source access error ({type(error).__name__}); skipping Qdrant purge."
        )
        return
    local_path = _local_source_path(entry)
    if local_path is not None and _local_source_accessible(local_path):
        logger.warning(
            f"Loader '{loader_id}' reached failure threshold ({failures}/{threshold}), but its source "
            f"'{local_path}' is still accessible; skipping Qdrant purge."
        )
        return
    if user_config is None or opt_config is None:
        logger.warning(
            f"Loader '{loader_id}' reached failure threshold ({failures}/{threshold}) but no "
            "user_config/opt_config was provided; skipping Qdrant purge."
        )
        return
    message = (
        f"Loader '{loader_id}' reached failure threshold ({failures}/{threshold}); "
        "purging all its documents from Qdrant."
    )
    logger.error(message)
    if progress is not None:
        progress.emit("Phase 2/4 Load", message)
    delete_collection(loader_id, user_config, opt_config)


def _local_source_path(entry: Dict[str, Any]) -> Optional[str]:
    """Return the filesystem path of a local loader (DirectoryLoader, CSVLoader), else None."""
    if entry.get("loader_type") in ("DirectoryLoader", "CSVLoader"):
        path = entry.get("path")
        return str(path) if path else None
    return None


def _local_source_accessible(path: str) -> bool:
    """Return True if a local file or directory source can still be read."""
    if os.path.isdir(path):
        return is_directory_readable(path)
    try:
        with open(path, "rb") as f:
            f.read(1)
        return True
    except OSError:
        return False


def _entry_source(entry: Dict[str, Any]) -> str:
    return str(
        entry.get("path")
        or entry.get("url")
        or entry.get("base_url")
        or entry.get("folder_path")
        or entry.get("document_library_id")
        or entry.get("loader_id")
        or "unknown-source"
    )


def _index_full_import(
    documents: List[Document],
    loader_id: str,
    user_config: Dict[str, Any],
    opt_config: Dict[str, Any],
    progress: Optional["ImportProgress"] = None,
) -> Tuple[RunStats, int]:
    """
    Index the documents of one loader during a full import and count what changed.

    A full import does not delete anything, so ``deleted`` is always 0 and sources
    that are in the store but no longer at the source still count towards the
    document total. ``index()`` skips chunks that already exist.
    """
    existing_map: Dict[str, str] = get_documents(loader_id, user_config, opt_config) if loader_id else {}

    loaded_hash_by_source: Dict[str, str] = {}
    for doc in documents:
        loaded_hash_by_source.setdefault(str(doc.metadata.get("source", "")), doc.metadata.get("content_hash", ""))

    added = sum(1 for source in loaded_hash_by_source if source not in existing_map)
    changed = sum(
        1 for source, content_hash in loaded_hash_by_source.items()
        if source in existing_map and existing_map[source] != content_hash
    )
    unchanged = len(loaded_hash_by_source) - added - changed

    if progress is not None:
        progress.start_indexing(len(documents))
    index(documents, user_config, opt_config, progress=progress)

    document_count = len(set(existing_map) | set(loaded_hash_by_source))
    return RunStats(added=added, changed=changed, unchanged=unchanged), document_count


def process_configuration_entries(
    config_entries: List[Dict[str, Any]],
    user_config: Dict[str, Any],
    opt_config: Dict[str, Any],
    import_state: Optional["ImportState"] = None,
    progress: Optional["ImportProgress"] = None,
    collect_documents: bool = False,
) -> Tuple[List[Document], int]:
    """
    Full import: load every configured source and index it, one loader at a time.

    Each loader is loaded and then indexed before the next one starts, so its run
    record in ``import_state`` (duration, counts, outcome) covers loading *and*
    indexing, and a failing loader does not prevent the others from being indexed.

    Args:
        config_entries (list): List of configuration entries.
        user_config (Dict[str, Any]): User configuration dict (must contain ``collection_name``).
        opt_config (Dict[str, Any]): Optimisation configuration dict.
        import_state (Optional[ImportState]): If given, every loader run is recorded and
                                              failures increment the consecutive-failure counter.
        progress (Optional[ImportProgress]): Progress reporter.
        collect_documents (bool): Return all loaded documents (e.g. for ``--save-documents``).
                                  Off by default to avoid holding every source in memory.

    Returns:
        Tuple[List[Document], int]: The loaded documents (empty unless ``collect_documents``)
                                    and the total number of documents loaded.
    """

    all_documents: List[Document] = []
    total_loaded = 0

    for entry_idx, entry in enumerate(config_entries, start=1):
        loader_type = entry.get("loader_type")

        if not loader_type:
            logger.error(f"Invalid configuration entry: {entry}")
            continue

        loader_id = entry.get("loader_id") or ""
        track_state = import_state is not None and bool(loader_id)
        failed_sources: Dict[str, str] = {}  # filled by the loaders: {source: error}
        failed_folders: Dict[str, str] = {}  # same for folders that cannot be listed
        try:
            logger.info(f"Processing entry: {entry}, please wait...")
            if progress is not None:
                progress.start_loader(entry_idx, loader_type, _entry_source(entry))
            if not loader_id:
                logger.warning(f"No loader_id specified for entry: {entry}.\nIt is recommended to set a unique loader_id for each loader.")
            if track_state:
                assert import_state is not None
                import_state.begin_run(loader_id, "full")
            if loader_type == "DirectoryLoader":
                path = entry.get("path")
                recursive = entry.get("recursive", False)
                silent_errors = entry.get("silent_errors", True)
                if not path:
                    logger.error("Missing 'path' for 'DirectoryLoader' in configuration entry.")
                    raise _LoaderSkipped("DirectoryLoader: missing 'path'")
                documents = load_from_directory(path, recursive=recursive, silent_errors=silent_errors, loader_id=loader_id, progress=progress, failed_sources=failed_sources)
                logger.info(f"Loaded {len(documents)} documents from {path} using {loader_type} for configuration entry with loader_id: {loader_id}.")
            elif loader_type == "CSVLoader":
                path = entry.get("path")
                if not path:
                    logger.error("Missing 'path' for 'CSVLoader' in configuration entry.")
                    raise _LoaderSkipped("CSVLoader: missing 'path'")
                documents = load_from_csv(path)
                # CSVLoader does not set loader_id, source or content_hash — populate them here
                for doc in documents:
                    doc.metadata["loader_id"] = loader_id
                    doc.metadata["source"] = path
                    doc.metadata["content_hash"] = hashlib.sha256(doc.page_content.encode("utf-8")).hexdigest()
                logger.info(f"Loaded {len(documents)} documents from {path} using {loader_type}.")
            elif loader_type == "HTMLLoader":
                url = entry.get("url")
                depth = entry.get("depth", 0)
                if not url or not isinstance(depth, int) or depth < -1:
                    logger.error(f"Invalid configuration for HTMLLoader: {entry}")
                    raise _LoaderSkipped("HTMLLoader: invalid configuration")
                documents = load_html_content(url, depth=depth, loader_id=loader_id, progress=progress, failed_sources=failed_sources)
                logger.info(f"Loaded {len(documents)} documents from {url} using {loader_type}.")
            elif loader_type == "SharepointLoader":
                client_id = entry.get("client_id")
                client_secret = entry.get("client_secret")
                document_library_id = entry.get("document_library_id")
                tenant_id = entry.get("tenant_id", "common")
                folder_path = entry.get("folder_path")
                folder_id = entry.get("folder_id")
                site_id = entry.get("site_id")
                object_ids = entry.get("object_ids")

                recursive = entry.get("recursive", False)
                if isinstance(recursive, str):
                    recursive = recursive.lower() == "true"

                auth_with_token = entry.get("auth_with_token", False)
                if isinstance(auth_with_token, str):
                    auth_with_token = auth_with_token.lower() == "true"

                reset_token = entry.get("reset_token", False)
                if isinstance(reset_token, str):
                    reset_token = reset_token.lower() == "true"

                if not client_id or not client_secret or not tenant_id or not document_library_id:
                    logger.error(
                        f"Invalid configuration for SharepointLoader: Missing required parameters. Entry: {entry}")
                    raise _LoaderSkipped("SharepointLoader: missing required parameters")

                documents = load_from_sharepoint(
                    client_id=client_id,
                    client_secret=client_secret,
                    document_library_id=document_library_id,
                    folder_path=folder_path,
                    folder_id=folder_id,
                    object_ids=object_ids,
                    recursive=recursive,
                    auth_with_token=auth_with_token,
                    reset_token=reset_token,
                    tenant_id=tenant_id,
                    site_id=site_id,
                    loader_id=loader_id,
                    progress=progress,
                    failed_sources=failed_sources,
                    failed_folders=failed_folders,
                )
                logger.info(f"Loaded {len(documents)} documents from SharePoint using {loader_type}.")

            elif loader_type == "DrupalLoader":
                base_url = entry.get("base_url")
                content_types = entry.get("content_types", [])
                if not base_url or not content_types:
                    logger.error(f"Invalid configuration for DrupalLoader: Missing 'base_url' or 'content_types'. Entry: {entry}")
                    raise _LoaderSkipped("DrupalLoader: missing 'base_url' or 'content_types'")
                auth_type = str(entry.get("auth_type", "none"))
                username = str(entry.get("username", ""))
                password = str(entry.get("password", ""))
                token = str(entry.get("token", ""))
                text_fields = entry.get("text_fields")  # None → loader uses default
                page_size = int(entry.get("page_size", 50))
                language = str(entry.get("language", ""))
                documents = load_from_drupal(
                    base_url=str(base_url),
                    content_types=list(content_types),
                    loader_id=loader_id,
                    auth_type=auth_type,
                    username=username,
                    password=password,
                    token=token,
                    text_fields=text_fields,
                    page_size=page_size,
                    language=language,
                    progress=progress,
                    entry_config=entry,
                )
                logger.info(f"Loaded {len(documents)} documents from Drupal ({base_url}) using {loader_type}.")
            elif loader_type == "JiraLoader":
                base_url = str(entry.get("base_url", ""))
                auth_type = str(entry.get("auth_type", "basic"))
                username = str(entry.get("username", "") or os.environ.get("JIRA_USERNAME", ""))
                password = str(entry.get("password", "") or os.environ.get("JIRA_API_TOKEN", ""))
                token = str(entry.get("token", ""))
                jql = str(entry.get("jql", ""))
                projects = entry.get("projects", [])
                issue_types = entry.get("issue_types", [])
                page_size = int(entry.get("page_size", 50))
                max_issues = int(entry.get("max_issues", 0))
                include_comments = entry.get("include_comments", False)
                if isinstance(include_comments, str):
                    include_comments = include_comments.lower() == "true"

                if not base_url:
                    logger.error(f"Invalid configuration for JiraLoader: Missing 'base_url'. Entry: {entry}")
                    raise _LoaderSkipped("JiraLoader: missing 'base_url'")

                documents = load_from_jira(
                    base_url=base_url,
                    loader_id=loader_id,
                    auth_type=auth_type,
                    username=username,
                    password=password,
                    token=token,
                    jql=jql,
                    projects=list(projects) if isinstance(projects, list) else [],
                    issue_types=list(issue_types) if isinstance(issue_types, list) else [],
                    page_size=page_size,
                    include_comments=bool(include_comments),
                    max_issues=max_issues,
                    progress=progress,
                )
                logger.info(f"Loaded {len(documents)} documents from Jira ({base_url}) using {loader_type}.")
            elif loader_type == "MediaWikiLoader":
                base_url = str(entry.get("base_url", ""))
                auth_type = str(entry.get("auth_type", "none"))
                username = str(entry.get("username", ""))
                password = str(entry.get("password", ""))
                token = str(entry.get("token", ""))
                namespaces = entry.get("namespaces", [0])
                page_size = int(entry.get("page_size", 50))

                if not base_url:
                    logger.error(f"Invalid configuration for MediaWikiLoader: Missing 'base_url'. Entry: {entry}")
                    raise _LoaderSkipped("MediaWikiLoader: missing 'base_url'")

                documents = load_from_mediawiki(
                    base_url=base_url,
                    loader_id=loader_id,
                    auth_type=auth_type,
                    username=username,
                    password=password,
                    token=token,
                    namespaces=list(namespaces) if isinstance(namespaces, list) else [0],
                    page_size=page_size,
                    progress=progress,
                )
                logger.info(f"Loaded {len(documents)} documents from MediaWiki ({base_url}) using {loader_type}.")
            else:
                logger.error(f"Unknown loader type: {loader_type}")
                raise _LoaderSkipped(f"unknown loader_type '{loader_type}'")
            for doc in documents:
                doc.metadata["loader_id"] = loader_id
            if progress is not None:
                progress.finish_loader(len(documents))
                progress.record_failed_documents(failed_sources)
                progress.record_failed_folders(failed_folders)

            # Index this loader's documents before moving on to the next loader
            stats, document_count = _index_full_import(documents, loader_id, user_config, opt_config, progress=progress)
            total_loaded += len(documents)
            if collect_documents:
                all_documents.extend(documents)
            if track_state:
                assert import_state is not None
                if failed_folders:
                    _keep_earlier_failures(import_state, loader_id, documents, failed_sources)
                import_state.finish_run(
                    loader_id, stats, document_count, failed_sources=failed_sources, failed_folders=failed_folders,
                )

        except _LoaderSkipped as skipped:
            logger.warning(f"Loader '{loader_id}' skipped: {skipped}")
            if track_state:
                assert import_state is not None
                import_state.skip_run(loader_id, str(skipped))

        except Exception as e:
            logger.error(f"Error processing entry {entry}: {e}")
            if progress is not None:
                progress.record_loader_failure(loader_id, str(e))
            if track_state:
                assert import_state is not None
                import_state.fail_run(loader_id, f"{type(e).__name__}: {e}", access_error=isinstance(e, LoaderAccessError))
                _purge_if_threshold_exceeded(loader_id, entry, import_state, user_config, opt_config, progress=progress, error=e)

    return all_documents, total_loaded


def _keep_earlier_failures(
    import_state: "ImportState", loader_id: str, docs: List[Document], failed_sources: Dict[str, str],
) -> None:
    """Keep documents marked for a retry that were not loaded: they may be in a folder that cannot be listed."""
    loaded = _sources_of(docs)
    for source, error in import_state.get_failed_sources(loader_id).items():
        if source not in loaded:
            failed_sources.setdefault(source, error)


def _sources_of(docs: List[Document]) -> Set[str]:
    """Return the distinct document sources of a list of (possibly chunked) Documents."""
    return {str(doc.metadata.get("source", "")) for doc in docs}


def _index_initial(
    docs: List[Document],
    user_config: Dict[str, Any],
    opt_config: Dict[str, Any],
    progress: Optional["ImportProgress"] = None,
) -> Tuple[RunStats, int]:
    """Index all documents of a loader that has nothing in the store yet."""
    if progress is not None:
        progress.start_indexing(len(docs))
    index(docs, user_config, opt_config, progress=progress)
    source_count = len(_sources_of(docs))
    return RunStats(added=source_count), source_count


def _apply_full_load(
    all_docs: List[Document],
    existing_map: Dict[str, str],
    is_initial: bool,
    loader_id: str,
    user_config: Dict[str, Any],
    opt_config: Dict[str, Any],
    progress: Optional["ImportProgress"] = None,
    failed_sources: Collection[str] = (),
) -> Tuple[RunStats, int]:
    """Apply a complete load of a source: index everything on the first run, else hash-compare."""
    if is_initial:
        return _index_initial(all_docs, user_config, opt_config, progress=progress)
    stats = _delta_by_source(
        all_docs, existing_map, loader_id, user_config, opt_config, progress=progress, failed_sources=failed_sources,
    )
    # The store now holds the freshly loaded sources plus the kept versions of unreadable ones (in `unchanged`)
    return stats, stats.added + stats.changed + stats.unchanged


def _apply_two_pass_delta(
    label: str,
    loader_id: str,
    existing_map: Dict[str, str],
    current_ids: Set[str],
    changed_docs: List[Document],
    user_config: Dict[str, Any],
    opt_config: Dict[str, Any],
    progress: Optional["ImportProgress"] = None,
) -> Tuple[RunStats, int]:
    """
    Apply the result of a 2-pass delta (intelligent loaders) to the store.

    Args:
        label (str): Loader name for log messages (e.g. ``"Drupal"``).
        existing_map (Dict[str, str]): ``{source: content_hash}`` currently in the store.
        current_ids (Set[str]): All source IDs currently present at the source (pass 1).
        changed_docs (List[Document]): Documents changed since the last import (pass 2).

    Returns:
        Tuple[RunStats, int]: Run statistics and the number of documents in the store afterwards.
    """
    deleted_paths = [p for p in existing_map if p not in current_ids]
    if deleted_paths:
        logger.info(f"{label} '{loader_id}': deleting {len(deleted_paths)} removed documents")
        delete_documents(loader_id, deleted_paths, user_config, opt_config)

    sources_to_delete = [doc.metadata.get("source", "") for doc in changed_docs]
    if sources_to_delete:
        delete_documents(loader_id, sources_to_delete, user_config, opt_config)
    if progress is not None:
        progress.start_indexing(len(changed_docs))
    index(changed_docs, user_config, opt_config, progress=progress)

    changed_sources = _sources_of(changed_docs)
    added = sum(1 for source in changed_sources if source not in existing_map)
    changed = len(changed_sources) - added
    unchanged = max(0, len(existing_map) - len(deleted_paths) - changed)
    stats = RunStats(added=added, changed=changed, deleted=len(deleted_paths), unchanged=unchanged)

    logger.info(
        f"{label} '{loader_id}': {stats.deleted} deleted, {stats.added} added, "
        f"{stats.changed} changed, {stats.unchanged} unchanged"
    )
    if progress is not None:
        progress.emit(
            "Phase 2/4 Load",
            f"Delta applied | added {stats.added} | changed {stats.changed} | deleted {stats.deleted}",
        )
    return stats, stats.added + stats.changed + stats.unchanged


def process_delta_imports(
    config_entries: List[Dict[str, Any]],
    user_config: Dict[str, Any],
    opt_config: Dict[str, Any],
    import_state: "ImportState",
    progress: Optional["ImportProgress"] = None,
) -> None:
    """
    Perform a delta import for all configured loaders.

    Dispatches between two strategies:

    - **Intelligent loaders** (Drupal, SharePoint, Jira, MediaWiki): 2-pass approach —
      fetch all current document IDs to detect deletions, then load only changed
      documents using a server-side timestamp filter.
    - **Normal loaders** (DirectoryLoader, HTMLLoader, CSVLoader): full load followed
      by content-hash comparison to detect additions, changes, and deletions.

    Every loader run is recorded in ``import_state``: start, duration, outcome and the
    number of added/changed/deleted/unchanged documents. The delta watermark is only
    advanced on success, so a failed run will be retried in full on the next call.

    Args:
        config_entries (List[Dict[str, Any]]): Loader configuration entries from the
                                               importer config file.
        user_config (Dict[str, Any]): User configuration dict (must contain
                                      ``collection_name``).
        opt_config (Dict[str, Any]): Optimisation configuration dict.
        import_state (ImportState): ImportState instance for run bookkeeping.
    """
    for entry_idx, entry in enumerate(config_entries, start=1):
        if stop_loading:
            logger.info("Delta import stopped by user.")
            break

        loader_type = entry.get("loader_type")
        loader_id = entry.get("loader_id") or ""

        if not loader_type or not loader_id:
            logger.error(f"process_delta_imports: entry missing loader_type or loader_id: {entry}")
            continue

        stats = RunStats()
        document_count: Optional[int] = None
        failed_sources: Dict[str, str] = {}  # filled by the loaders: {source: error}
        failed_folders: Dict[str, str] = {}  # same for folders that cannot be listed
        try:
            loaded_document_count = 0
            if progress is not None:
                progress.start_loader(entry_idx, loader_type, _entry_source(entry))
            last_import_time = import_state.get_last_import_time(loader_id)
            import_state.begin_run(loader_id, "delta")

            # Retrieve existing Qdrant documents for this loader as {source: content_hash} map
            existing_map: Dict[str, str] = get_documents(loader_id, user_config, opt_config)
            is_initial = len(existing_map) == 0
            if is_initial:
                import_state.set_run_mode(loader_id, "initial")
            full_load = is_initial or last_import_time is None

            logger.info(
                f"Delta import '{loader_id}': is_initial={is_initial}, "
                f"last_import_time={last_import_time}, existing_docs={len(existing_map)}"
            )

            # ----------------------------------------------------------------
            # INTELLIGENT LOADERS: Drupal / SharePoint / Jira / MediaWiki
            # 2-pass: (1) fetch all current IDs → detect deletions,
            #          (2) load only changed documents via timestamp filter
            # Without a prior timestamp: full load + hash comparison.
            # ----------------------------------------------------------------
            if loader_type == "DrupalLoader":
                base_url = entry.get("base_url")
                if not base_url:
                    raise _LoaderSkipped("DrupalLoader: missing 'base_url'")
                base_url = str(base_url)
                drupal_args: Dict[str, Any] = dict(
                    base_url=base_url,
                    content_types=entry.get("content_types", []),
                    auth_type=str(entry.get("auth_type", "none")),
                    username=str(entry.get("username", "")),
                    password=str(entry.get("password", "")),
                    token=str(entry.get("token", "")),
                    page_size=int(entry.get("page_size", 50)),
                    language=str(entry.get("language", "")),
                    entry_config=entry,
                )
                text_fields = entry.get("text_fields")

                if full_load:
                    logger.info(f"Drupal '{loader_id}': full load (initial={is_initial})")
                    all_docs = load_from_drupal(
                        loader_id=loader_id, text_fields=text_fields, progress=progress, **drupal_args,
                    )
                    loaded_document_count = len(all_docs)
                    stats, document_count = _apply_full_load(
                        all_docs, existing_map, is_initial, loader_id, user_config, opt_config, progress=progress,
                    )
                else:
                    assert last_import_time is not None
                    logger.info(f"Drupal '{loader_id}': 2-pass delta since {last_import_time.isoformat()}")
                    current_ids = set(get_all_drupal_document_ids(**drupal_args))
                    changed_docs = load_from_drupal(
                        loader_id=loader_id, text_fields=text_fields, since=last_import_time,
                        progress=progress, **drupal_args,
                    )
                    loaded_document_count = len(changed_docs)
                    stats, document_count = _apply_two_pass_delta(
                        "Drupal", loader_id, existing_map, current_ids, changed_docs,
                        user_config, opt_config, progress=progress,
                    )

            elif loader_type == "SharepointLoader":
                sharepoint_args: Dict[str, Any] = dict(
                    client_id=entry.get("client_id", ""),
                    client_secret=entry.get("client_secret", ""),
                    document_library_id=entry.get("document_library_id", ""),
                    folder_path=entry.get("folder_path"),
                    folder_id=entry.get("folder_id"),
                    recursive=entry.get("recursive", False),
                    auth_with_token=entry.get("auth_with_token", True),
                    reset_token=entry.get("reset_token", False),
                    tenant_id=entry.get("tenant_id", "common"),
                    site_id=entry.get("site_id"),
                )

                if full_load:
                    logger.info(f"SharePoint '{loader_id}': full load (initial={is_initial})")
                    all_docs = load_from_sharepoint(
                        loader_id=loader_id, progress=progress, failed_sources=failed_sources,
                        failed_folders=failed_folders, **sharepoint_args,
                    )
                    loaded_document_count = len(all_docs)
                    if failed_folders:
                        _keep_earlier_failures(import_state, loader_id, all_docs, failed_sources)
                    stats, document_count = _apply_full_load(
                        all_docs, existing_map, is_initial, loader_id, user_config, opt_config, progress=progress,
                        # With an incomplete listing no document may be taken for deleted
                        failed_sources=set(failed_sources) | (set(existing_map) if failed_folders else set()),
                    )
                else:
                    assert last_import_time is not None
                    logger.info(f"SharePoint '{loader_id}': 2-pass delta since {last_import_time.isoformat()}")
                    current_ids = set(get_all_sharepoint_document_ids(failed_folders=failed_folders, **sharepoint_args))
                    changed_docs = load_from_sharepoint(
                        loader_id=loader_id, since=last_import_time, progress=progress,
                        failed_sources=failed_sources,
                        failed_folders=failed_folders,
                        retry_sources=import_state.get_failed_sources(loader_id),
                        **sharepoint_args,
                    )
                    if failed_folders:
                        # The listing is incomplete: a missing document may be in one of these folders
                        current_ids |= set(existing_map)
                        _keep_earlier_failures(import_state, loader_id, changed_docs, failed_sources)
                    loaded_document_count = len(changed_docs)
                    stats, document_count = _apply_two_pass_delta(
                        "SharePoint", loader_id, existing_map, current_ids, changed_docs,
                        user_config, opt_config, progress=progress,
                    )

            elif loader_type == "JiraLoader":
                include_comments = entry.get("include_comments", False)
                if isinstance(include_comments, str):
                    include_comments = include_comments.lower() == "true"
                projects = entry.get("projects", [])
                issue_types = entry.get("issue_types", [])
                jira_args: Dict[str, Any] = dict(
                    base_url=str(entry.get("base_url", "")),
                    auth_type=str(entry.get("auth_type", "basic")),
                    username=str(entry.get("username", "") or os.environ.get("JIRA_USERNAME", "")),
                    password=str(entry.get("password", "") or os.environ.get("JIRA_API_TOKEN", "")),
                    token=str(entry.get("token", "")),
                    jql=str(entry.get("jql", "")),
                    projects=list(projects) if isinstance(projects, list) else [],
                    issue_types=list(issue_types) if isinstance(issue_types, list) else [],
                    page_size=int(entry.get("page_size", 50)),
                )
                jira_load_args: Dict[str, Any] = dict(
                    loader_id=loader_id,
                    include_comments=bool(include_comments),
                    max_issues=int(entry.get("max_issues", 0)),
                    progress=progress,
                )

                if full_load:
                    logger.info(f"Jira '{loader_id}': full load (initial={is_initial})")
                    all_docs = load_from_jira(**jira_args, **jira_load_args)
                    loaded_document_count = len(all_docs)
                    stats, document_count = _apply_full_load(
                        all_docs, existing_map, is_initial, loader_id, user_config, opt_config, progress=progress,
                    )
                else:
                    assert last_import_time is not None
                    logger.info(f"Jira '{loader_id}': 2-pass delta since {last_import_time.isoformat()}")
                    current_ids = set(get_all_jira_document_ids(**jira_args))
                    changed_docs = load_from_jira(**jira_args, **jira_load_args, since=last_import_time)
                    loaded_document_count = len(changed_docs)
                    stats, document_count = _apply_two_pass_delta(
                        "Jira", loader_id, existing_map, current_ids, changed_docs,
                        user_config, opt_config, progress=progress,
                    )

            elif loader_type == "MediaWikiLoader":
                base_url = str(entry.get("base_url", ""))
                namespaces = entry.get("namespaces", [0])
                mediawiki_args: Dict[str, Any] = dict(
                    base_url=base_url,
                    auth_type=str(entry.get("auth_type", "none")),
                    username=str(entry.get("username", "")),
                    password=str(entry.get("password", "")),
                    token=str(entry.get("token", "")),
                    namespaces=list(namespaces) if isinstance(namespaces, list) else [0],
                    page_size=int(entry.get("page_size", 100)),
                )

                if full_load:
                    logger.info(f"MediaWiki '{loader_id}': full load (initial={is_initial})")
                    all_docs = load_from_mediawiki(loader_id=loader_id, progress=progress, **mediawiki_args)
                    loaded_document_count = len(all_docs)
                    stats, document_count = _apply_full_load(
                        all_docs, existing_map, is_initial, loader_id, user_config, opt_config, progress=progress,
                    )
                else:
                    assert last_import_time is not None
                    logger.info(f"MediaWiki '{loader_id}': 2-pass delta since {last_import_time.isoformat()}")
                    try:
                        current_ids = set(get_all_mediawiki_document_ids(**mediawiki_args))

                        # Fail-safe: avoid mass deletions if source snapshot is unexpectedly empty.
                        if existing_map and not current_ids:
                            logger.error(
                                "MediaWiki '%s': ID snapshot is empty while %s indexed docs exist. "
                                "Skipping delta run to protect index.",
                                loader_id,
                                len(existing_map),
                            )
                            if progress is not None:
                                progress.emit(
                                    "Phase 2/4 Load",
                                    "MediaWiki source unavailable or inconsistent; delta skipped to protect index",
                                    source=base_url,
                                )
                            raise _LoaderSkipped("MediaWiki ID snapshot is empty; delta skipped to protect index")

                        changed_docs = load_from_mediawiki(
                            loader_id=loader_id, since=last_import_time, progress=progress, **mediawiki_args,
                        )
                    except MediaWikiSourceUnavailable as exc:
                        logger.error(
                            "MediaWiki '%s': source unavailable; skipping delta run without index changes: %s",
                            loader_id,
                            exc,
                        )
                        if progress is not None:
                            progress.emit(
                                "Phase 2/4 Load",
                                "MediaWiki source unavailable; no index changes applied",
                                source=base_url,
                            )
                        raise _LoaderSkipped(f"MediaWiki source unavailable: {exc}") from exc

                    loaded_document_count = len(changed_docs)
                    stats, document_count = _apply_two_pass_delta(
                        "MediaWiki", loader_id, existing_map, current_ids, changed_docs,
                        user_config, opt_config, progress=progress,
                    )

            # ----------------------------------------------------------------
            # NORMAL LOADERS: Directory / HTML / CSV — hash comparison
            # ----------------------------------------------------------------
            elif loader_type == "DirectoryLoader":
                path = entry.get("path")
                if not path:
                    raise _LoaderSkipped("DirectoryLoader: missing 'path'")
                all_docs = load_from_directory(
                    path,
                    recursive=entry.get("recursive", False),
                    silent_errors=entry.get("silent_errors", True),
                    loader_id=loader_id,
                    progress=progress,
                    failed_sources=failed_sources,
                )
                loaded_document_count = len(all_docs)
                stats, document_count = _apply_full_load(
                    all_docs, existing_map, is_initial, loader_id, user_config, opt_config, progress=progress,
                    failed_sources=failed_sources,
                )

            elif loader_type == "HTMLLoader":
                url = entry.get("url")
                depth = entry.get("depth", 0)
                if not url:
                    raise _LoaderSkipped("HTMLLoader: missing 'url'")
                all_docs = load_html_content(url, depth=depth, loader_id=loader_id, progress=progress, failed_sources=failed_sources)
                loaded_document_count = len(all_docs)
                stats, document_count = _apply_full_load(
                    all_docs, existing_map, is_initial, loader_id, user_config, opt_config, progress=progress,
                    failed_sources=failed_sources,
                )

            elif loader_type == "CSVLoader":
                path = entry.get("path")
                if not path:
                    raise _LoaderSkipped("CSVLoader: missing 'path'")
                all_docs = load_from_csv(path)
                for doc in all_docs:
                    doc.metadata["loader_id"] = loader_id
                    doc.metadata["source"] = path
                    doc.metadata["content_hash"] = hashlib.sha256(doc.page_content.encode("utf-8")).hexdigest()
                loaded_document_count = len(all_docs)
                stats, document_count = _apply_full_load(
                    all_docs, existing_map, is_initial, loader_id, user_config, opt_config, progress=progress,
                )

            else:
                raise _LoaderSkipped(f"unknown loader_type '{loader_type}'")

            import_state.finish_run(
                loader_id, stats, document_count, failed_sources=failed_sources, failed_folders=failed_folders,
            )
            logger.info(f"Delta import '{loader_id}': completed successfully.")
            if progress is not None:
                progress.finish_loader(loaded_document_count)
                progress.record_failed_documents(failed_sources)
                progress.record_failed_folders(failed_folders)

        except _LoaderSkipped as skipped:
            logger.warning(f"process_delta_imports: loader '{loader_id}' skipped: {skipped}")
            import_state.skip_run(loader_id, str(skipped))

        except Exception as e:
            logger.error(f"process_delta_imports: error processing loader '{loader_id}': {e}", exc_info=True)
            if progress is not None:
                progress.record_loader_failure(loader_id, str(e))
            import_state.fail_run(loader_id, f"{type(e).__name__}: {e}", access_error=isinstance(e, LoaderAccessError))
            _purge_if_threshold_exceeded(loader_id, entry, import_state, user_config, opt_config, progress=progress, error=e)


def _delta_by_source(
    all_docs: List[Document],
    existing_map: Dict[str, str],
    loader_id: str,
    user_config: Dict[str, Any],
    opt_config: Dict[str, Any],
    progress: Optional["ImportProgress"] = None,
    failed_sources: Collection[str] = (),
) -> RunStats:
    """
    Hash-based delta import for normal loaders (DirectoryLoader, HTMLLoader, CSVLoader).

    Each loader guarantees exactly one Document per source (PDF pages merged, HTML
    elements merged), so ``content_hash`` on that Document is the raw-file hash and
    directly comparable to the value stored in Qdrant by ``get_documents()``.

    - Deletes Qdrant chunks (bulk) for sources that no longer exist in the new load.
    - Calls ``update_documents`` for sources whose content_hash has changed or that
      are entirely new (update_documents handles delete-then-reindex internally).
    - Leaves unchanged sources untouched.
    - Leaves sources in ``failed_sources`` untouched: they still exist but could not be
      read, so their absence from ``all_docs`` does not mean they were deleted.

    Args:
        all_docs (List[Document]): All documents returned by the loader for this run.
        existing_map (Dict[str, str]): Mapping of ``{source: content_hash}``.
        loader_id (str): Unique loader identifier.
        user_config (Dict[str, Any]): User configuration dict (must contain
                                      ``collection_name``).
        opt_config (Dict[str, Any]): Optimisation configuration dict.
        failed_sources (Collection[str]): Sources the loader could not read in this run.

    Returns:
        RunStats: Number of added, changed, deleted and unchanged sources.
    """
    # Group freshly loaded documents by source (1 source = 1 Document after loader merging)
    new_docs_by_source: Dict[str, List[Document]] = {}
    for doc in all_docs:
        source: str = doc.metadata.get("source", "")
        new_docs_by_source.setdefault(source, []).append(doc)

    # All loaders guarantee exactly one Document per source (PDF pages merged,
    # HTML elements merged), so content_hash on docs[0] is directly comparable
    # to the value returned by get_documents() from Qdrant.
    new_hash_by_source: Dict[str, str] = {
        source: docs[0].metadata.get("content_hash", "")
        for source, docs in new_docs_by_source.items()
    }

    # Bulk-delete sources that are no longer present in the fresh load
    missing_sources = [s for s in existing_map if s not in new_docs_by_source]
    deleted_sources: List[str] = [s for s in missing_sources if s not in failed_sources]
    kept_count = len(missing_sources) - len(deleted_sources)
    if deleted_sources:
        delete_documents(loader_id, deleted_sources, user_config, opt_config)

    # Update changed and new sources via update_documents (delete-then-reindex)
    changed_docs: List[Document] = []
    added_count = 0
    changed_count = 0
    for source, docs in new_docs_by_source.items():
        if source not in existing_map:
            added_count += 1
            changed_docs.extend(docs)
        elif existing_map[source] != new_hash_by_source[source]:
            changed_count += 1
            changed_docs.extend(docs)

    if changed_docs:
        update_documents(loader_id, changed_docs, user_config, opt_config, progress=progress)

    stats = RunStats(
        added=added_count,
        changed=changed_count,
        deleted=len(deleted_sources),
        unchanged=len(new_docs_by_source) - added_count - changed_count + kept_count,
    )
    if progress is not None:
        progress.emit(
            "Phase 2/4 Load",
            f"Delta compared | added {stats.added} | changed {stats.changed} | deleted {stats.deleted}",
            processed=stats.added + stats.changed + stats.deleted,
            total=len(new_docs_by_source) + stats.deleted,
        )
    logger.info(
        f"_delta_by_source '{loader_id}': {stats.deleted} deleted, {stats.added} added, "
        f"{stats.changed} changed, {stats.unchanged} unchanged ({len(changed_docs)} documents re-indexed)"
    )
    return stats
