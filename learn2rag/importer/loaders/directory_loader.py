"""
directory_loader.py

Description:
This module handles loading documents from directories.

Author: Kyrill Meyer
Version: 0.0.10
Institution: IFDT
Creation Date: June 10, 2025
Last Modified: December 16, 2026
"""
import hashlib
import logging
import os
import sys
from datetime import datetime
from functools import partial
from typing import Any, Callable, Dict, Iterator, List, Union, Optional, TYPE_CHECKING
from learn2rag.safe_streams import install_safe_std_streams
from ..globals import stop_loading
from ..loaders.errors import LoaderAccessError, LoaderProcessingError
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, UnstructuredFileLoader
from langchain_core.documents import Document

if TYPE_CHECKING:
    from ..utils.progress import ImportProgress

# supress pdfminer-Warnings
logging.getLogger("pdfminer").setLevel(logging.ERROR)

# initialize logger
logger = logging.getLogger("Learn2RAGImporter")

_DIRECTORY_STATUS_INTERVAL = 25


def _console_progress_enabled() -> bool:
    """Show the tqdm progress bar only when stderr is an interactive terminal.

    stderr is wrapped in a SafeStream first, so if the terminal disappears later
    (e.g. the SSH session is closed while a scheduled import runs), writes from
    tqdm are silently dropped instead of failing with EIO.
    """
    install_safe_std_streams()
    try:
        return sys.stderr is not None and sys.stderr.isatty()
    except (OSError, ValueError):
        return False


def is_directory_readable(path: str) -> bool:
    """Return True if ``path`` is an existing directory whose entries can be listed."""
    try:
        if not os.path.isdir(path):
            return False
        with os.scandir(path) as it:
            next(it, None)
        return True
    except OSError:
        return False


class _FailureRecordingLoader:
    """Per-file loader that records the file in ``failed_sources`` before re-raising its error.

    ``DirectoryLoader`` with ``silent_errors`` only logs unreadable files, which makes
    them indistinguishable from deleted files for the delta import.
    """

    def __init__(self, loader_cls: Callable[..., Any], failed_sources: Dict[str, str], file_path: str, **kwargs: Any) -> None:
        self._loader_cls = loader_cls
        self._failed_sources = failed_sources
        self._file_path = file_path
        self._kwargs = kwargs

    def lazy_load(self) -> Iterator[Document]:
        try:
            # load() instead of lazy_load(): a file that fails halfway must not yield partial content
            documents = self._loader_cls(self._file_path, **self._kwargs).load()
        except Exception as e:
            self._failed_sources[self._file_path] = f"{type(e).__name__}: {e}"
            raise
        yield from documents


def ensure_pandoc_available() -> None:
    """Checks if pandoc is available and downloads it with pypandoc if necessary."""
    try:
        import pypandoc # type: ignore
        try:
            version = pypandoc.get_pandoc_version()
            logger.info(f"Pandoc found, version: {version}")
        except OSError:
            logger.warning("Pandoc not found, trying to download with pypandoc, please be patient...")
            try:
                pypandoc.download_pandoc()
                logger.info("Pandoc successfully downloaded and installed.")
            except Exception as e:
                logger.error(f"Could not download pandoc: {e}")
    except ImportError:
        logger.warning("pypandoc is not installed. Install it with 'poetry add pypandoc' to manage pandoc automatically.")


def load_from_directory(path: str, recursive: Union[bool, str], silent_errors: bool = False, loader_id: str = "N/A", progress: Optional["ImportProgress"] = None, failed_sources: Optional[Dict[str, str]] = None) -> List[Document]:
    """
    Load documents from a directory and set metadata.

    Args:
        path (str): Path to the directory.
        recursive (bool): Whether to load documents recursively.
        failed_sources (dict): Filled with ``{file path: error}`` for every file that
                               exists but could not be read.

    Returns:
        list: List of documents with metadata.
    """

    # Check if pandoc is available (for RTF, DOCX etc.)
    ensure_pandoc_available()

    if progress is not None:
        progress.emit("Phase 2/4 Load", f"Scanning directory | recursive {recursive}", source=path)

    failures: Dict[str, str] = failed_sources if failed_sources is not None else {}
    documents = []
    if not os.path.isdir(path):
        raise LoaderAccessError(f"Directory '{path}' does not exist or is not accessible.")
    if isinstance(recursive, str):
        recursive = recursive.lower() == "true"


    text_loader_kwargs = {"autodetect_encoding": True, "detect_language_per_element": False, "mode": "single"}
    # tqdm progress bar only on an interactive console; without one, progress is
    # reported through ImportProgress only (see _console_progress_enabled).
    loader = DirectoryLoader(
        path,
        loader_cls=partial(_FailureRecordingLoader, UnstructuredFileLoader, failures),  # type: ignore[arg-type]
        show_progress=_console_progress_enabled(),
        loader_kwargs=text_loader_kwargs,
        recursive=recursive,
        silent_errors=silent_errors,
        glob=[
            "*.docx",
            "*.pptx",
            "*.xlsx",
            "*.txt",
            "*.csv",
            "*.html",
            "*.md",
            "*.rtf",
            "*.odt",
            "*.epub",
        ]
    )
    # use pypdf instead of unstructured[pdf] for better performance and stability, especially with large PDFs
    pdf_loader = DirectoryLoader(
        path,
        glob="*.pdf",
        loader_cls=partial(_FailureRecordingLoader, PyPDFLoader, failures),  # type: ignore[arg-type]
        loader_kwargs={"mode": "single"},
        recursive=recursive,
        silent_errors=silent_errors,
    )
   
    #external dependencies 
    # doc - requires libreoffice
    # epub - requires pandoc

    #loader = DirectoryLoader(path, show_progress=True, silent_errors=True, recursive=False)
    try:
        other_docs = loader.load()
        pdf_docs = pdf_loader.load()
        loaded_documents = other_docs + pdf_docs
        if progress is not None:
            progress.emit(
                "Phase 2/4 Load",
                "Directory scan finished",
                processed=0,
                total=len(loaded_documents),
                source=path,
            )
    except Exception as e:
        logger.error(f"Error loading documents from directory: {e}")
        # Only treat the error as a source access problem if the directory really is
        # gone or unreadable; otherwise it is a processing error (e.g. broken stderr)
        # that must not count towards purging the loader's documents.
        if not is_directory_readable(path):
            raise LoaderAccessError(f"Error loading documents from directory '{path}': {e}") from e
        raise LoaderProcessingError(
            f"Error processing documents from directory '{path}' (directory is still readable): {e}"
        ) from e
    
    for doc in loaded_documents:
        if stop_loading:
            logger.info("Loading process stopped by user.")
            break
        try:
            if isinstance(doc, Document):
                # Hash raw file bytes so the Document carries a stable, source-level hash
                # directly comparable to the value stored in Qdrant by get_documents().
                try:
                    with open(doc.metadata["source"], "rb") as _f:
                        content_hash = hashlib.sha256(_f.read()).hexdigest()
                except OSError:
                    content_hash = hashlib.sha256(doc.page_content.encode("utf-8")).hexdigest()
                doc.metadata["content_hash"] = content_hash

                # get file metadata
                try:
                    stat_info = os.stat(doc.metadata["source"])
                    doc.metadata["file_size"] = stat_info.st_size
                    doc.metadata["file_mtime"] = datetime.fromtimestamp(stat_info.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                except OSError as e:
                    logger.warning(f"Could not get file metadata for {doc.metadata['source']}: {e}")
                    doc.metadata["file_size"] = "N/A"
                    doc.metadata["file_mtime"] = "N/A"
            else:
                logger.warning(f"Document is not of type Document: {type(doc)}. Skipping.")
                continue

            # set metadata for each document
            doc.metadata["source_path"] = path
  
            relative_path = os.path.relpath(doc.metadata["source"], path)
            doc.metadata["relative_path"] = relative_path
            doc.metadata["file_extension"] = doc.metadata.get("source", "").split(".")[-1]
            doc.metadata["process_date"] = datetime.now().strftime("%Y-%m-%d")
            doc.metadata["process_time"] = datetime.now().strftime("%H:%M:%S")
            doc.metadata["loader_type"] = "DirectoryLoader"
            doc.metadata["loader_id"] = loader_id

            documents.append(doc)
            logger.debug(f"Loaded file: {doc.metadata.get('source', 'Unknown')}")
            if progress is not None and len(documents) % _DIRECTORY_STATUS_INTERVAL == 0:
                progress.emit(
                    "Phase 2/4 Load",
                    "Directory files processed",
                    processed=len(documents),
                    total=len(loaded_documents),
                    source=path,
                )
        except Exception as e:
            error_str = str(e)
            doc_source = getattr(doc, 'metadata', {}).get('source', 'Unknown')
            failures[doc_source] = f"{type(e).__name__}: {e}"
            if (
                "tesseract is not installed" in error_str
                or "pandoc is not installed" in error_str
                or "libreoffice" in error_str or "soffice" in error_str
            ):
                logger.warning(f"System dependency missing for file: {doc_source}\nError: {e}")
                continue
            else:
                logger.error(f"Error processing document {doc_source}: {e}")
                continue
    if documents:
        file_types = [doc.metadata.get("file_extension", "unknown") for doc in documents]
        type_count = {ext: file_types.count(ext) for ext in set(file_types)}
        logger.info(f"Loaded {len(documents)} documents from '{path}'. File types: {type_count}")
        if progress is not None:
            progress.emit(
                "Phase 2/4 Load",
                f"Directory load finished | file types {type_count}",
                processed=len(documents),
                total=len(loaded_documents),
                source=path,
            )

    else:
        logger.warning(f"No documents found in directory: {path}")
    return documents
