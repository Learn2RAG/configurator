"""
sharepoint_loader.py

Description:
This module handles loading documents from SharePoint.
It includes robust handling for App-Only Authentication (Client Credentials)
and Site-Specific contexts.

Author: Kyrill Meyer
Version: 0.0.10
Institution: IFDT
Creation Date: January 14, 2026
Last Modified: December 16, 2026
"""

import hashlib
import logging
import tempfile
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Collection, Dict, List, Optional, Any, Union, TYPE_CHECKING
from langchain_community.document_loaders import UnstructuredFileLoader, TextLoader, UnstructuredExcelLoader, PyPDFLoader
from langchain_core.documents import Document
from O365 import Account, FileSystemTokenBackend  # type: ignore
from unstructured.partition.common import UnsupportedFileFormatError
from ..globals import stop_loading
from ..loaders.errors import LoaderAccessError, LoaderProcessingError

if TYPE_CHECKING:
    from ..utils.progress import ImportProgress

# initialize logger
logger = logging.getLogger("Learn2RAGImporter")

_SHAREPOINT_STATUS_INTERVAL = 25

# Images have no extractable text (no OCR available), so they are never downloaded or indexed
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".gif", ".webp", ".heic"}

# Formats for which the TextLoader fallback would only produce garbage
_BINARY_DOCUMENT_SUFFIXES = {".pdf", ".docx", ".doc", ".xlsx", ".xls", ".pptx", ".ppt", ".odt", ".epub"}


class _UnsupportedFileType(Exception):
    """The file type has no parser at all (e.g. video, archive); retrying is pointless."""


def _is_image(item: Any) -> bool:
    return Path(str(item.name)).suffix.lower() in _IMAGE_SUFFIXES


def _parse_file(file_path: Path, original_item: Any, loader_id: str = "N/A") -> List[Document]:
    """
    Parses file using the robust UnstructuredFileLoader.

    Raises:
        LoaderProcessingError: The file could not be read. No placeholder document is
            returned, because its ``source`` would replace the indexed version with nothing.
        _UnsupportedFileType: There is no parser for this type of file.
    """
    docs: List[Document] = []
    # One hash for the entire file so all chunks share the same value,
    # enabling unambiguous deduplication by source URL in get_documents_by_loader_id.
    file_hash = hashlib.sha256(file_path.read_bytes()).hexdigest()
    
    # Check file extension (lowercase)
    suffix = file_path.suffix.lower()

    try:
        loader: Union[UnstructuredExcelLoader, PyPDFLoader, UnstructuredFileLoader, TextLoader]
        
        # SPECIAL HANDLING FOR EXCEL
        if suffix in [".xlsx", ".xls"]:
            logger.info(f"Detected Excel file: {file_path.name} - using UnstructuredExcelLoader")
            # mode="single" combines the sheet into one document
            try:
                loader = UnstructuredExcelLoader(str(file_path), mode="single")
                docs = loader.load()
            except Exception as e_xls:
                # Fallback to Pandas if Unstructured fails (e.g. missing msoffcrypto)
                if "msoffcrypto" in str(e_xls) or "ImportError" in str(type(e_xls)):
                    logger.warning(f"Unstructured failed for Excel ({e_xls}). Attempting Pandas fallback...")
                    import pandas as pd
                    # Read all sheets; requires 'openpyxl' or 'xlrd'
                    dfs = pd.read_excel(str(file_path), sheet_name=None)
                    text_content = []
                    for sheet_name, df in dfs.items():
                        # Convert dataframe to string representation
                        text_content.append(f"--- Sheet: {sheet_name} ---\n{df.to_string(index=False)}")
                    
                    if not text_content:
                            text_content = ["Empty Excel file"]
                            
                    docs = [Document(
                        page_content="\n\n".join(text_content),
                        metadata={"source": original_item.web_url}
                    )]
                else:
                    raise e_xls

        # SPECIAL HANDLING FOR PDF (using PyPDFLoader to avoid unstructured dependencies)
        elif suffix == ".pdf":
            logger.info(f"Detected PDF file: {file_path.name} - using PyPDFLoader")
            loader = PyPDFLoader(str(file_path), mode="single")
            docs = loader.load()

        else:
            # STANDARD: Smart Parsing with Unstructured for PDF, Word, HTML etc.
            # mode="single" combines the file content into one document
            loader = UnstructuredFileLoader(str(file_path),mode="single")
            docs = loader.load()

        # Enrich metadata for all extracted chunks/pages
        for doc in docs:
            # delete existing 'file_directory' metadata to avoid confusion since the local temp path is not relevant
            if "file_directory" in doc.metadata:
                del doc.metadata["file_directory"]

            # We keep existing metadata from Unstructured and add our own
            doc.metadata.update({
                "source": original_item.web_url,
                "document_id": original_item.object_id,
                "name": original_item.name,
                "created": str(original_item.created),
                "modified": str(original_item.modified),
                "loader": "SharePointLoader",
                "loader_id": loader_id,
                "content_hash": file_hash,
            })
        return docs

    except Exception as e_unstructured:
        logger.warning(f"Unstructured parsing failed for {file_path.name}: {e_unstructured}")
        
        # FALLBACK to simple TextLoader (for .txt, .csv, .py, .json, Logs, etc.)
        try:
             # Skip fallback for binary formats where text loader produces garbage
            if suffix in _BINARY_DOCUMENT_SUFFIXES:
                 raise Exception("Skipping TextLoader fallback for binary format.")

            logger.info(f"Attempting fallback to TextLoader for {file_path.name}...")
            loader = TextLoader(str(file_path), encoding="utf-8", autodetect_encoding=True)
            docs = loader.load()
        except Exception as e_text:
            logger.warning(f"TextLoader fallback also failed: {e_text}")
            if isinstance(e_unstructured, UnsupportedFileFormatError) and suffix not in _BINARY_DOCUMENT_SUFFIXES:
                raise _UnsupportedFileType(str(e_unstructured)) from e_unstructured
            raise LoaderProcessingError(f"{type(e_unstructured).__name__}: {e_unstructured}") from e_unstructured
        
        # Enrich metadata for fallback docs as well
        for doc in docs:
            doc.metadata.update({
                "source": original_item.web_url,
                "document_id": original_item.object_id,
                "name": original_item.name,
                "created": str(original_item.created),
                "modified": str(original_item.modified),
                "loader": "SharePointLoader",
                "loader_id": loader_id,
                "content_hash": file_hash,
            })
        
        return docs
    
def reset_o365_token() -> None:
    """
    Reset the O365 token by deleting the token file.
    This forces a new authentication on the next load attempt.
    """
    token_path = Path.home() / ".credentials" / "o365_token.txt"
    if token_path.exists():
        token_path.unlink()
        logger.info("O365 token has been reset (file deleted).")
    else:
        logger.info("O365 token file does not exist; nothing to reset.")

def _authenticate_directly_with_o365(client_id: str, client_secret: str, tenant_id: str) -> None:
    """
    Helper function to authenticate directly using the O365 library.
    This ensures the tenant_id is correctly used for URL generation.
    """
    credentials = (client_id, client_secret)
    token_path_obj = Path.home() / ".credentials" / "o365_token.txt"
    token_backend = FileSystemTokenBackend(token_path=Path.home() / ".credentials", token_filename="o365_token.txt")
    
    account = Account(credentials, auth_flow_type='credentials', tenant_id=tenant_id, token_backend=token_backend)
    
    if token_path_obj.exists():
        logger.info(f"ℹ️ Found existing token file at: {token_path_obj} (Size: {token_path_obj.stat().st_size} bytes)")

    if not account.is_authenticated:
        logger.info("Attempting automatic background login (Client Credentials Flow)...")
        if account.authenticate():
            logger.info("✅ Automatic login successful!")

            if token_path_obj.exists():
                logger.info(f"💾 Token file successfully created/updated at: {token_path_obj}")
                logger.info(f"   New Size: {token_path_obj.stat().st_size} bytes")
            else:
                logger.warning("⚠️ Authentication succeeded, but the token file was NOT found on disk.")
        else:
            logger.error("❌ Automatic login failed. Check Azure 'Application Permissions' and Admin Consent.")
    else:
        logger.info("O365 Library reports: Already authenticated.")

def _list_available_drives(account: Account, search_term: Optional[str] = None) -> None:
    """
    Helper to list available drives/sites visible to the app.
    This helps in finding the correct Drive ID.
    """
    try:
        logger.info("Attempting to list available Drives (Document Libraries) for debugging...")
        sp = account.sharepoint() 
        
        # case 1: try root
        site = sp.get_root_site()
        if site:
            logger.info(f"Root Site found: {site.name} (ID: {site.object_id})")
            try:
                drives = site.list_document_libraries()
                for d in drives:
                    logger.info(f" -> Found Drive: Name='{d.name}', ID='{d.object_id}', WebUrl='{d.web_url}'")
            except Exception as e:
                logger.warning(f"Could not list libraries for root: {e}")
        else:
            logger.warning("Could not retrieve Root Site.")

        # case 2: search
        if search_term:
            logger.info(f"[2/2] Searching for sites containing '{search_term}'...")
            found_sites = sp.search_site(search_term)
            
            if found_sites:
                for site in found_sites:
                    logger.info(f"   ► Site match: '{site.name}' (ID: {site.object_id})")
                    try:
                        drives = site.list_document_libraries()
                        if drives:
                            for d in drives:
                                logger.info(f"      -> Drive found: Name='{d.name}', ID='{d.object_id}', Url='{d.web_url}'")
                        else:
                            logger.info("      (No Document Libraries found in this site)")
                    except Exception as drive_err:
                        logger.warning(f"      Could not list drives for this site: {drive_err}")
            else:
                logger.info(f"   No sites found matching '{search_term}'.")
        
        logger.info("---------------- DIAGNOSIS END ----------------")

    except Exception as e:
        logger.error(f"Error while listing available drives: {e}")

def _is_not_found(error: Exception) -> bool:
    return getattr(getattr(error, "response", None), "status_code", None) in (404, 410)


def _list_folder(drive: Any, folder: Any) -> Optional[List[Any]]:
    """
    List a folder that was found at the source earlier in the same run.

    Returns:
        Optional[List[Any]]: The items, or ``None`` if the folder has been deleted meanwhile.

    Raises:
        LoaderProcessingError: The folder exists but cannot be listed. Its files must not be
            taken for deleted, and the error must not count towards purging the source.
    """
    try:
        # list() fetches all result pages here, so that an error on a later page is noticed as well
        return list(folder.get_items())
    except Exception as list_error:
        try:
            drive.get_item(folder.object_id)
        except Exception as lookup_error:
            if _is_not_found(lookup_error):
                return None
        raise LoaderProcessingError(
            f"SharePoint folder '{folder.name}' exists but could not be listed: {list_error}"
        ) from list_error


def _list_subfolder(drive: Any, folder: Any, failed_folders: Optional[Dict[str, str]]) -> List[Any]:
    """
    List a subfolder; a deleted subfolder is empty.

    A subfolder that exists but cannot be listed is added to ``failed_folders`` as
    ``{web_url: error}`` and treated as empty. The caller must then not delete anything,
    because the result is incomplete. Without ``failed_folders`` the error is raised.
    """
    try:
        items = _list_folder(drive, folder)
    except LoaderProcessingError as e:
        if failed_folders is None:
            raise
        logger.error(str(e))
        failed_folders[str(folder.web_url or folder.name)] = str(e)
        return []
    if items is None:
        logger.warning(f"Folder no longer exists: {folder.name}")
        return []
    return items


def _list_start_folder(drive: Any, folder_id: Optional[str] = None) -> List[Any]:
    """
    List the configured start folder (the drive root without ``folder_id``).

    Raises:
        LoaderAccessError: The folder does not exist or its existence cannot be confirmed.
            This counts towards the failure threshold after which the source is purged.
        LoaderProcessingError: The folder exists but cannot be listed.
    """
    label = f"start folder '{folder_id}'" if folder_id else "root folder"
    try:
        start = drive.get_item(folder_id) if folder_id else drive.get_root_folder()
    except Exception as e:
        reason = "does not exist" if _is_not_found(e) else "could not be accessed"
        raise LoaderAccessError(f"SharePoint {label} {reason}: {e}") from e
    if start is None:
        raise LoaderAccessError(f"SharePoint {label} could not be accessed.")
    if folder_id and not start.is_folder:
        return [start]
    items = _list_folder(drive, start)
    if items is None:
        raise LoaderAccessError(f"SharePoint {label} does not exist.")
    return items


def _resolve_folder_path(drive: Any, folder_path: str) -> Optional[str]:
    """
    Return the ID of the folder at ``folder_path`` (slash-separated, relative to the library root).

    Names are compared case-insensitively like in SharePoint. A path without any
    folder name (e.g. ``"/"``) means the library root and returns ``None``.

    Raises:
        LoaderAccessError: The folder does not exist or the library root is not accessible.
        LoaderProcessingError: A folder on the path exists but cannot be listed.
    """
    parts = [part.strip() for part in folder_path.split("/") if part.strip()]
    if not parts:
        return None
    items: Optional[List[Any]] = _list_start_folder(drive)
    folder: Any = None
    for index, part in enumerate(parts):
        if index > 0:
            items = _list_folder(drive, folder)
        folder = next(
            (item for item in items or [] if item.is_folder and item.name.casefold() == part.casefold()), None,
        )
        if folder is None:
            raise LoaderAccessError(f"SharePoint folder path '{folder_path}' does not exist: '{part}' not found.")
    return str(folder.object_id)


def _load_items_manual_traversal(drive: Any, folder_id: Optional[str] = None, recursive: bool = True, loader_id: str = "N/A", since: Optional[datetime] = None, progress: Optional["ImportProgress"] = None, progress_source: Optional[str] = None, failed_sources: Optional[Dict[str, str]] = None, retry_sources: Collection[str] = (), failed_folders: Optional[Dict[str, str]] = None) -> List[Document]:
    """
    Internal helper to manually traverse and load items into Document objects.
    This bypasses LangChain's internal 'storage()' call which fails in App-Only context.
    It initiates downloads and uses Unstructured for parsing.

    Files that cannot be downloaded or parsed are added to ``failed_sources`` as
    ``{web_url: error}``. Files in ``retry_sources`` are loaded even if they have
    not been modified since ``since``.

    Raises LoaderAccessError or LoaderProcessingError if the start folder cannot be
    listed. For subfolders see ``_list_subfolder()``.
    """
    documents: List[Document] = []
    
    # 1. Determine entry point
    logger.info(f"Accessing folder by ID: {folder_id}" if folder_id else "Accessing root of the drive...")
    items = _list_start_folder(drive, folder_id)

    # Create temporary directory for downloads
    temp_dir = Path(tempfile.mkdtemp())
    logger.info(f"Created temp directory for downloads: {temp_dir}")

    try:
        def _process_folder_items(item_list: Any) -> None:
            for item in item_list:
                if stop_loading: return

                if item.is_folder and recursive:
                    if progress is not None:
                        progress.emit(
                            "Phase 2/4 Load",
                            f"SharePoint folder | {item.name}",
                            processed=len(documents),
                            source=progress_source,
                        )
                    _process_folder_items(_list_subfolder(drive, item, failed_folders))
                
                elif item.is_file:
                    if _is_image(item):
                        logger.debug(f"Skipping image without extractable text: {item.name}")
                        continue
                    try:
                        # Seit-Filter: Dateien überspringen, die vor `since` zuletzt geändert wurden
                        if since is not None and item.web_url not in retry_sources:
                            item_modified = item.modified
                            if item_modified is not None:
                                # Sicherstellen, dass beide tz-aware sind
                                since_utc = since.astimezone(timezone.utc) if since.tzinfo else since.replace(tzinfo=timezone.utc)
                                item_modified_utc = item_modified.astimezone(timezone.utc) if item_modified.tzinfo else item_modified.replace(tzinfo=timezone.utc)
                                if item_modified_utc < since_utc:
                                    logger.debug(f"Skipping unchanged file (modified={item_modified_utc.isoformat()}): {item.name}")
                                    continue

                        # 2. Download file
                        local_file_path = temp_dir / item.name
                        try:
                            if not item.download(to_path=temp_dir) or not local_file_path.exists():
                                raise LoaderProcessingError("Download failed")

                            # 3. Parse file using Unstructured
                            logger.info(f"Parsing with Unstructured: {item.name} ...")
                            documents.extend(_parse_file(local_file_path, item, loader_id=loader_id))
                        finally:
                            # Clean up immediately to save space
                            local_file_path.unlink(missing_ok=True)

                        if progress is not None and len(documents) % _SHAREPOINT_STATUS_INTERVAL == 0:
                            progress.emit(
                                "Phase 2/4 Load",
                                "SharePoint files processed",
                                processed=len(documents),
                                source=progress_source,
                            )

                    except _UnsupportedFileType as e:
                        logger.warning(f"Skipping file of unsupported type {item.name}: {e}")

                    except Exception as e:
                        logger.error(f"Error processing file {item.name}: {e}")
                        if failed_sources is not None and item.web_url:
                            failed_sources[item.web_url] = str(e)

        _process_folder_items(items)

    finally:
        # 4. Clean up the entire temp folder
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
            logger.debug("Cleaned up temp directory.")

    return documents


def _list_items_web_urls(drive: Any, folder_id: Optional[str] = None, recursive: bool = True, failed_folders: Optional[Dict[str, str]] = None) -> List[str]:
    """
    Traverse SharePoint files without downloading and collect their web URLs (images excluded).

    Intended for deletion detection in the 2-pass delta import: compare the returned
    set against the paths stored in Qdrant to find files that have been removed.

    Args:
        drive (Any): Authenticated O365 Drive object.
        folder_id (Optional[str]): Object ID of the folder to start from.
                                    Uses the drive root when ``None``.
        recursive (bool): Whether to traverse sub-folders recursively (default ``True``).

    Returns:
        List[str]: Web URLs of all files found, e.g.
                   ``["https://tenant.sharepoint.com/.../file.pdf"]``.

    Raises:
        LoaderAccessError, LoaderProcessingError: The start folder could not be listed.
            For subfolders see ``_list_subfolder()``: if ``failed_folders`` is not empty
            afterwards, the list is partial and must not be used to detect deletions.
    """
    urls: List[str] = []

    def _collect(items: List[Any]) -> None:
        for item in items:
            if item.is_folder and recursive:
                _collect(_list_subfolder(drive, item, failed_folders))
            elif item.is_file:
                # Images are not indexed; leaving them out also removes the
                # placeholder texts that earlier versions indexed for them
                if item.web_url and not _is_image(item):
                    urls.append(item.web_url)

    _collect(_list_start_folder(drive, folder_id))
    return urls


def get_all_sharepoint_document_ids(
    client_id: str,
    client_secret: str,
    document_library_id: str,
    folder_path: Optional[str] = None,
    folder_id: Optional[str] = None,
    recursive: bool = False,
    auth_with_token: bool = True,
    reset_token: bool = False,
    tenant_id: str = "common",
    site_id: Optional[str] = None,
    failed_folders: Optional[Dict[str, str]] = None,
) -> List[str]:
    """
    Retrieve the web URL for every file in a SharePoint document library without loading content.

    Intended for deletion detection in the 2-pass delta import: compare the returned
    set against the paths stored in Qdrant to find files that have been removed.

    Args:
        client_id (str): Azure AD application (client) ID.
        client_secret (str): Azure AD client secret.
        document_library_id (str): GUID of the SharePoint document library (Drive ID).
        folder_path (Optional[str]): Slash-separated path to a sub-folder relative to
                                      the library root, e.g. ``"Docs/Reports"``.
        folder_id (Optional[str]): Object ID of the entry-point folder; takes precedence
                                    over ``folder_path`` when both are provided.
        recursive (bool): Whether to traverse sub-folders recursively (default ``False``).
        auth_with_token (bool): Use cached O365 token when available (default ``True``).
        reset_token (bool): Delete the cached token before authenticating (default ``False``).
        tenant_id (str): Azure AD tenant ID or ``"common"`` (default).
        site_id (Optional[str]): SharePoint site ID; when provided, the library is looked
                                  up on that specific site rather than the root site.
        failed_folders (Optional[Dict[str, str]]): Filled with ``{web_url: error}`` for every
                                  subfolder that exists but cannot be listed. If it is not empty
                                  afterwards, the returned list is partial.

    Returns:
        List[str]: Web URLs of all files found, e.g.
                   ``["https://tenant.sharepoint.com/.../file.pdf"]``.
    """
    if reset_token:
        reset_o365_token()

    token_path = Path.home() / ".credentials" / "o365_token.txt"
    token_backend = FileSystemTokenBackend(token_path=Path.home() / ".credentials", token_filename="o365_token.txt")

    if (not auth_with_token) or (not token_path.exists()):
        if tenant_id and tenant_id != "common":
            _authenticate_directly_with_o365(client_id, client_secret, tenant_id)
        else:
            logger.error("get_all_sharepoint_document_ids: No valid authentication method available.")
            raise LoaderAccessError("SharePointLoader could not authenticate using the provided client credentials.")

    # Same connection as in load_from_sharepoint(): app-only authentication, drive looked up via its site
    account = Account((client_id, client_secret), auth_flow_type='credentials', tenant_id=tenant_id, token_backend=token_backend)

    if not account.is_authenticated:
        logger.error("get_all_sharepoint_document_ids: Authentication failed.")
        raise LoaderAccessError("SharePointLoader authentication failed.")

    try:
        sp = account.sharepoint()
        site = sp.get_site(site_id) if site_id else sp.get_root_site()
        drive = site.get_document_library(document_library_id)
        if not drive:
            logger.error(f"get_all_sharepoint_document_ids: Drive not found: {document_library_id}")
            raise LoaderAccessError(f"SharePoint document library '{document_library_id}' could not be accessed.")

        if folder_path and not folder_id:
            folder_id = _resolve_folder_path(drive, folder_path)
        return _list_items_web_urls(drive, folder_id=folder_id, recursive=recursive, failed_folders=failed_folders)

    except LoaderProcessingError:
        raise  # the source exists, so this must not become a LoaderAccessError
    except Exception as e:
        logger.error(f"get_all_sharepoint_document_ids: error: {e}")
        raise LoaderAccessError(f"SharePointLoader could not list document IDs: {e}") from e


def load_from_sharepoint(client_id: str, client_secret: str, document_library_id: str, 
                         folder_path: Optional[str] = None, folder_id: Optional[str] = None, 
                         object_ids: Optional[List[str]] = None, recursive: bool = False, 
                         auth_with_token: bool = True, load_extended_metadata: bool = True,
                         reset_token: bool = False, tenant_id: str = "common",
                         site_id: Optional[str] = None, loader_id: str = "N/A",
                         since: Optional[datetime] = None, progress: Optional["ImportProgress"] = None,
                         failed_sources: Optional[Dict[str, str]] = None,
                         retry_sources: Collection[str] = (),
                         failed_folders: Optional[Dict[str, str]] = None) -> List[Document]:
    """
    Load documents from SharePoint and set metadata.

    Files that cannot be read are left out of the result and added to
    ``failed_sources`` as ``{web_url: error}``. Files in ``retry_sources`` (failed in
    an earlier run) are loaded regardless of the ``since`` filter. Subfolders that
    exist but cannot be listed are added to ``failed_folders`` in the same way.
    """

    documents: List[Document] = []
    progress_source = folder_path or document_library_id

    if progress is not None:
        progress.emit(
            "Phase 2/4 Load",
            f"SharePoint load started | recursive {recursive}",
            source=progress_source,
        )

    # Reset token if requested
    if reset_token:
        reset_o365_token()

    token_path = Path.home() / ".credentials" / "o365_token.txt"
    token_backend = FileSystemTokenBackend(token_path=Path.home() / ".credentials", token_filename="o365_token.txt")
    
    # Check if we need to authenticate
    if (not auth_with_token) or (not token_path.exists()):
        if tenant_id and tenant_id != "common":
            logger.info("Performing O365 authentication using Tenant ID")
            _authenticate_directly_with_o365(client_id, client_secret, tenant_id)
            auth_with_token = True
        else:
            logger.warning("No Tenant ID provided or Tenant ID is 'common'.")
            raise LoaderAccessError("SharePointLoader could not authenticate using the provided credentials.")
    else:
        logger.info(f"Using existing O365 token found at: {token_path}")
        logger.info("To force a new authentication (e.g., if token expired), set 'reset_token': 'True' in your configuration.")

    # --- Robust Logic Implementation ---
    # We construct the O365 Account object to manually fetch the Drive.
    # This avoids the "There isn't a Drive with id" error common in standard LangChain loader with App-Only Auth.
    
    try:
        credentials = (client_id, client_secret)
        account = Account(credentials, auth_flow_type='credentials', tenant_id=tenant_id, token_backend=token_backend)
        
        if not account.is_authenticated:
            # Fallback 
             logger.warning("Account seemingly not authenticated in main load logic. Check logs.")
             raise LoaderAccessError("SharePointLoader authentication failed during document load.")

        drive = None
        
        # 1. Try: specific Site ID (if provided)
        if site_id:
            logger.info(f"Connecting to specific Site ID: {site_id[:20]}...")
            site = account.sharepoint().get_site(site_id)
            drive = site.get_document_library(document_library_id)
        
        # 2. Try: Document Library directly from Root
        else:
            logger.info("Connecting to Root Site...")
            site = account.sharepoint().get_root_site()
            drive = site.get_document_library(document_library_id)
        
        if not drive:
            raise LoaderAccessError(f"Drive/Library not found with ID {document_library_id}")

        logger.info(f"Successfully connected to Library: {drive.name}")
        progress_source = folder_path or drive.name or document_library_id
        
        # Load documents using internal helper function
        # Start folder: folder_id, else folder_path, else the root of the drive
        if folder_path and not folder_id:
            folder_id = _resolve_folder_path(drive, folder_path)
        loaded_docs = _load_items_manual_traversal(drive, folder_id=folder_id, recursive=recursive, loader_id=loader_id, since=since, progress=progress, progress_source=progress_source, failed_sources=failed_sources, retry_sources=retry_sources, failed_folders=failed_folders)
        
        logger.info(f"Found {len(loaded_docs)} documents.")
        if progress is not None:
            progress.emit(
                "Phase 2/4 Load",
                "SharePoint load finished",
                processed=len(loaded_docs),
                source=progress_source,
            )

        for doc in loaded_docs:
            if stop_loading:
                logger.info("Loading process stopped by user.")
                break
            documents.append(doc)

    except LoaderProcessingError:
        raise  # the source exists, so this must not become a LoaderAccessError
    except Exception as e:
        logger.error(f"Error loading documents from SharePoint: {e}")
        raise LoaderAccessError(f"SharePointLoader could not load documents: {e}") from e
        
        # --- Diagnosis Helper ---
        err_str = str(e)
        if "There isn't a Drive with id" in err_str or "404 Client Error" in err_str or "Drive/Library not found" in err_str:
            logger.info("Diagnosis: The provided Document Library ID seems incorrect or not accessible.")
            
            if account and account.is_authenticated:
                 # Hardcode search term here or intelligently guess
                 # For production use, consider reading from config, but here we leave "frost" as an example
                 logger.info("Starting diagnosis scan...")
                 _list_available_drives(account, search_term="frost") 
        # ---------------------------------------

    return documents