"""
html_loader.py

Description:
This module handles loading documents from HTML sources.

Author: Kyrill Meyer
Institution: IFDT
Version: 0.0.9
Creation Date: July 28, 2025
Last Modified: August 31, 2026
"""

import hashlib
import os
import tempfile
import warnings
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from datetime import datetime

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
from typing import List, Optional, Set, TYPE_CHECKING
from urllib.parse import urldefrag, urlparse, urljoin
from ..globals import stop_loading
from langchain_community.document_loaders import UnstructuredHTMLLoader
from langchain_core.documents import Document
from ..loaders.errors import LoaderAccessError
import logging
import requests

if TYPE_CHECKING:
    from ..utils.progress import ImportProgress


# initialize logger
logger = logging.getLogger("Learn2RAGImporter")
statusLogger = logging.getLogger('status')


# Extensions that mark the last path segment as a page rather than a folder
_PAGE_EXTENSIONS = ('.html', '.htm', '.xhtml', '.shtml', '.php', '.asp', '.aspx', '.jsp')


def _site_root(path: str) -> str:
    """The folder a crawl is limited to, always ending in '/'.

    '/docs/' and '/docs' both mean the folder '/docs/'; a start page such as
    '/docs/index.html' means the folder it is in. Other dotted names such as
    '/docs/v1.2' are folders.
    """
    if path.endswith('/'):
        return path
    last_segment = path.rsplit('/', 1)[-1]
    if last_segment.lower().endswith(_PAGE_EXTENSIONS):
        return path[:-len(last_segment)]
    return path + '/'


# Seconds to wait for a page before counting it as temporarily unreachable
REQUEST_TIMEOUT = 30


def _is_temporary_failure(exc: requests.exceptions.RequestException) -> bool:
    """True for errors that may go away (timeouts, connection errors, 5xx, 429), False for e.g. 404."""
    if isinstance(exc, (requests.exceptions.Timeout, requests.exceptions.ConnectionError)):
        return True
    response = exc.response
    if response is None:
        return False
    return response.status_code >= 500 or response.status_code == 429


def _is_same_site(url: str, base_url: str) -> bool:
    """Check if url is on the same domain and under the same folder as base_url."""
    parsed_url = urlparse(url)
    parsed_base = urlparse(base_url)
    if parsed_url.scheme not in ('http', 'https'):
        return False
    if parsed_url.netloc != parsed_base.netloc:
        return False
    root = _site_root(parsed_base.path or '/')
    path = parsed_url.path or '/'
    return path.startswith(root) or path == root.rstrip('/')


def load_html_content(url: str, depth: int = 0, visited: Optional[Set[str]] = None, loader_id: str = "N/A", _base_url: Optional[str] = None, skipped: Optional[Set[str]] = None, progress: Optional["ImportProgress"] = None, _seen_hashes: Optional[Set[str]] = None, unreachable: Optional[Set[str]] = None) -> List[Document]:
    """
    Load HTML content from a URL and optionally follow links recursively.

    Args:
        url (str): The URL of the HTML page to load.
        depth (int): The depth of link traversal (default is 0).
            Use -1 to crawl the entire site (all links on the same domain
            and under the same path as the root URL).
        visited (set): A set of visited URLs to avoid duplicates.
        _base_url: Internal parameter to track the root URL for domain filtering.
        _seen_hashes: Internal parameter with the content hashes already loaded, so the
            same page reached under two URLs (e.g. '/' and '/index.html') is imported once.
        unreachable: Collects the linked pages that failed with an error that may go
            away (timeout, connection error, 5xx, 429). They and the pages only
            reachable through them are missing from the result.

    Returns:
        list: A list of LangChain Document objects with extracted content.
    """
    if visited is None:
        visited = set()

    if _base_url is None:
        _base_url = url

    if skipped is None:
        skipped = set()

    if _seen_hashes is None:
        _seen_hashes = set()

    if unreachable is None:
        unreachable = set()

    # '#section' links point to the same document
    url = urldefrag(url).url

    if url in visited:
        logger.info(f"Skipping already visited URL: {url}")
        return []

    visited.add(url)
    documents = []
    if progress is not None:
        progress.emit(
            "Phase 2/4 Load",
            f"Crawling URL | depth {depth} | skipped {len(skipped)}",
            processed=len(visited),
            source=url,
        )
    try:
        # Load the main page content
        response = requests.get(url, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
    except requests.exceptions.RequestException as exc:
        if _is_temporary_failure(exc):
            unreachable.add(url)
        raise LoaderAccessError(f"HTML source '{url}' is not reachable or returned an error: {exc}") from exc

    # Compute one hash for the entire page so all sub-documents share the same value.
    # This ensures that get_documents_by_loader_id can safely deduplicate by source URL
    # without ambiguity caused by different hashes for chunks of the same page.
    page_hash = hashlib.sha256(response.text.encode('utf-8')).hexdigest()
    is_duplicate = page_hash in _seen_hashes
    _seen_hashes.add(page_hash)

    try:

        # Save the HTML content to a temporary file for UnstructuredHTMLLoader
        with tempfile.NamedTemporaryFile(mode="w", suffix=".html", encoding="utf-8", delete=False) as f:
            f.write(response.text)
            temp_file = f.name

        # Use UnstructuredHTMLLoader to extract content
        loader = UnstructuredHTMLLoader(temp_file)
        page_documents = loader.load()
        # Extract meta properties using BeautifulSoup
        soup = BeautifulSoup(response.text, "html.parser")
        meta_tags = {meta.get("name", meta.get("property", "")): meta.get("content", "")
                     for meta in soup.find_all("meta") if meta.get("content")}
        
        # Merge all extracted elements into a single Document per URL so that
        # delta-import deduplication always works on a 1:1 source→document basis.
        valid_docs = [d for d in page_documents if isinstance(d, Document)]
        if is_duplicate:
            # Import the content once, but still follow the links below: relative links
            # and the remaining depth can differ between the two URLs
            logger.info(f"Not importing {url} again: same content as an already loaded page")
        elif not valid_docs:
            logger.warning(f"No valid documents extracted from {url}")
        else:
            if stop_loading:
                logger.info("Loading process stopped by user.")
            else:
                merged_content = "\n\n".join(d.page_content for d in valid_docs)
                merged_doc = Document(
                    page_content=merged_content,
                    metadata={
                        "source": url,
                        "content_hash": page_hash,
                        "process_date": datetime.now().strftime("%Y-%m-%d"),
                        "process_time": datetime.now().strftime("%H:%M:%S"),
                        "loader_type": "HTMLLoader",
                        "meta_properties": meta_tags,
                        "loader_id": loader_id,
                    },
                )
                documents.append(merged_doc)

        logger.info(f"Loaded content from {url}")
        if progress is not None:
            progress.emit(
                "Phase 2/4 Load",
                "Loaded URL content",
                processed=len(visited),
                source=url,
            )
        else:
            statusLogger.info('Importing, URLs found: %i', len(visited))

        # If depth > 0 or depth == -1, extract links and process them recursively
        if depth > 0 or depth == -1:
            soup = BeautifulSoup(response.text, "html.parser")
            links = [a["href"] for a in soup.find_all("a", href=True)]
            for link in links:
                if stop_loading:
                    break
                if isinstance(link, str):
                    # Resolve relative URLs
                    absolute_link = urljoin(url, link)
                    # Only follow links on the same domain and under the root path
                    if depth == -1 and not _is_same_site(absolute_link, _base_url):
                        skipped.add(absolute_link)
                        continue
                    try:
                        documents.extend(load_html_content(absolute_link, depth=-1 if depth == -1 else depth - 1, visited=visited, loader_id=loader_id, _base_url=_base_url, skipped=skipped, progress=progress, _seen_hashes=_seen_hashes, unreachable=unreachable))
                    except LoaderAccessError as exc:
                        # A broken link must not stop the crawl of this page's other links
                        logger.warning(f"Skipping unreachable link {absolute_link}: {exc}")
                        skipped.add(absolute_link)

    except Exception as e:
        logger.error(f"Error loading content from {url}: {e}")

    finally:
        # Delete the temporary file
        if 'temp_file' in locals() and os.path.exists(temp_file):
            os.remove(temp_file)
            logger.debug(f"Temporary file {temp_file} deleted.")

        if documents:
            meta_count = sum(len(doc.metadata.get("meta_properties", {})) for doc in documents)
            logger.info(
                f"Loaded {len(documents)} documents from '{url}'. "
                f"Total meta tags: {meta_count}. "
                f"Depth: {depth}."
            )
        else:
            logger.warning(f"No documents found for URL: {url}")

    return documents
