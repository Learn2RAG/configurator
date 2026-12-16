"""
html_loader.py

Description:
This module handles loading documents from HTML sources.

Author: Kyrill Meyer
Institution: IFDT
Version: 0.0.10
Creation Date: July 28, 2025
Last Modified: December 16, 2026
"""

import hashlib
import os
import tempfile
import warnings
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from datetime import datetime

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
from typing import Dict, List, Optional, Set, TYPE_CHECKING
from urllib.parse import urlparse, urljoin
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


def _is_same_site(url: str, base_url: str) -> bool:
    """Check if url is on the same domain and under the same path prefix as base_url."""
    parsed_url = urlparse(url)
    parsed_base = urlparse(base_url)
    if parsed_url.scheme not in ('http', 'https'):
        return False
    if parsed_url.netloc != parsed_base.netloc:
        return False
    base_path = parsed_base.path.rstrip('/')
    return not base_path or parsed_url.path.startswith(base_path)


def load_html_content(url: str, depth: int = 0, visited: Optional[Set[str]] = None, loader_id: str = "N/A", _base_url: Optional[str] = None, skipped: Optional[Set[str]] = None, progress: Optional["ImportProgress"] = None, failed_sources: Optional[Dict[str, str]] = None) -> List[Document]:
    """
    Load HTML content from a URL and optionally follow links recursively.

    Args:
        url (str): The URL of the HTML page to load.
        depth (int): The depth of link traversal (default is 0).
            Use -1 to crawl the entire site (all links on the same domain
            and under the same path as the root URL).
        visited (set): A set of visited URLs to avoid duplicates.
        _base_url: Internal parameter to track the root URL for domain filtering.
        failed_sources (dict): Filled with ``{url: error}`` for every page that could not
            be loaded or parsed. Pages that are gone (HTTP 404/410) are not included.

    Raises:
        LoaderAccessError: The root URL is not reachable. Unreachable linked pages do
            not raise, so that one broken link does not end the crawl.

    Returns:
        list: A list of LangChain Document objects with extracted content.
    """
    if visited is None:
        visited = set()

    is_root = _base_url is None
    if _base_url is None:
        _base_url = url

    if failed_sources is None:
        failed_sources = {}

    if skipped is None:
        skipped = set()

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
        response = requests.get(url)
        response.raise_for_status()
    except requests.exceptions.RequestException as exc:
        if not is_root:
            if exc.response is not None and exc.response.status_code in (404, 410):
                logger.warning(f"Linked page no longer exists: {url}")
            else:
                logger.error(f"Linked page could not be loaded: {url}: {exc}")
                failed_sources[url] = f"{type(exc).__name__}: {exc}"
            return []
        raise LoaderAccessError(f"HTML source '{url}' is not reachable or returned an error: {exc}") from exc

    try:

        # Save the HTML content to a temporary file for UnstructuredHTMLLoader
        with tempfile.NamedTemporaryFile(mode="w", suffix=".html", encoding="utf-8", delete=False) as f:
            f.write(response.text)
            temp_file = f.name

        # Use UnstructuredHTMLLoader to extract content
        loader = UnstructuredHTMLLoader(temp_file)
        page_documents = loader.load()
        # Compute one hash for the entire page so all sub-documents share the same value.
        # This ensures that get_documents_by_loader_id can safely deduplicate by source URL
        # without ambiguity caused by different hashes for chunks of the same page.
        page_hash = hashlib.sha256(response.text.encode('utf-8')).hexdigest()
        # Extract meta properties using BeautifulSoup
        soup = BeautifulSoup(response.text, "html.parser")
        meta_tags = {meta.get("name", meta.get("property", "")): meta.get("content", "")
                     for meta in soup.find_all("meta") if meta.get("content")}
        
        # Merge all extracted elements into a single Document per URL so that
        # delta-import deduplication always works on a 1:1 source→document basis.
        valid_docs = [d for d in page_documents if isinstance(d, Document)]
        if not valid_docs:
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

    except Exception as e:
        logger.error(f"Error loading content from {url}: {e}")
        failed_sources[url] = f"{type(e).__name__}: {e}"

    try:
        # The links are followed even if the page itself could not be parsed.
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
                    if urlparse(absolute_link).scheme not in ('http', 'https'):
                        continue  # mailto:, tel:, javascript: ...
                    if depth == -1:
                        # Only follow links on the same domain and under the root path
                        if not _is_same_site(absolute_link, _base_url):
                            skipped.add(absolute_link)
                            continue
                        documents.extend(load_html_content(absolute_link, depth=-1, visited=visited, loader_id=loader_id, _base_url=_base_url, skipped=skipped, progress=progress, failed_sources=failed_sources))
                    else:
                        documents.extend(load_html_content(absolute_link, depth=depth - 1, visited=visited, loader_id=loader_id, _base_url=_base_url, skipped=skipped, progress=progress, failed_sources=failed_sources))

    except Exception as e:
        logger.error(f"Error following links of {url}: {e}")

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
