"""Documents that cannot be read must keep their indexed version, be reported and be retried."""

import pathlib
import shutil
import tempfile
import unittest
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterator, List, Optional
from unittest.mock import MagicMock, patch

import requests
from langchain_core.documents import Document
from O365.sharepoint import Site  # type: ignore

from ..loaders.directory_loader import load_from_directory
from ..loaders.errors import LoaderAccessError, LoaderProcessingError
from ..loaders.html_loader import load_html_content
from ..loaders.process_loaders import process_configuration_entries, process_delta_imports
from ..loaders.sharepoint_loader import (
    _list_items_web_urls,
    _load_items_manual_traversal,
    get_all_sharepoint_document_ids,
    load_from_sharepoint,
)
from ..utils.import_state import ImportState, RunStats
from ..utils.progress import ImportProgress

_PL = "learn2rag.importer.loaders.process_loaders"
_USER_CONFIG: Dict[str, str] = {"collection_name": "test_collection"}
_SITE = "https://sp.example.com"
# Header of an encrypted Office file: no parser can read it
_BROKEN = bytes.fromhex("d0cf11e0a1b11ae1") + bytes(2000)
_OLD = datetime(2026, 1, 1, tzinfo=timezone.utc)
_LAST_IMPORT = datetime(2026, 6, 1, tzinfo=timezone.utc)
_NEW = datetime(2026, 7, 1, tzinfo=timezone.utc)


class _Item:
    """Minimal stand-in for an O365 drive file."""

    is_folder = False
    is_file = True

    def __init__(self, name: str, content: Optional[bytes], modified: datetime = _NEW) -> None:
        self.name = name
        self.web_url = f"{_SITE}/{name}"
        self.object_id = name
        self.created = _OLD
        self.modified = modified
        self._content = content  # None: download fails
        self.download_count = 0

    def download(self, to_path: pathlib.Path) -> bool:
        self.download_count += 1
        if self._content is None:
            return False
        (to_path / self.name).write_bytes(self._content)
        return True


def _http_error(status: int) -> requests.HTTPError:
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(f"HTTP {status}", response=response)


class _Folder:
    """Minimal stand-in for an O365 folder; ``list_status`` / ``get_status`` simulate HTTP errors."""

    is_folder = True
    is_file = False

    def __init__(
        self, name: str, *items: Any, list_status: Optional[int] = None, get_status: Optional[int] = None,
    ) -> None:
        self.name = self.object_id = name
        self.web_url = f"{_SITE}/{name}"
        self.items = items
        self.list_status = list_status
        self.get_status = get_status

    def get_items(self) -> Iterator[Any]:
        # Fails after the first items, like an error on a later result page
        yield from self.items
        if self.list_status is not None:
            raise _http_error(self.list_status)


class _Drive:
    def __init__(self, root: _Folder) -> None:
        self.name = "drive"
        self.root = root

    def get_root_folder(self) -> _Folder:
        return self.root

    def get_item(self, object_id: str) -> Any:
        pending: List[Any] = [self.root]
        while pending:
            item = pending.pop()
            if item.object_id == object_id:
                if getattr(item, "get_status", None) is not None:
                    raise _http_error(item.get_status)
                return item
            pending.extend(getattr(item, "items", ()))
        raise _http_error(404)


def _drive(*items: Any) -> _Drive:
    return _Drive(_Folder("root", *items))


def _sources(docs: List[Document]) -> List[str]:
    return [doc.metadata["source"] for doc in docs]


class SharePointTraversalTestCase(unittest.TestCase):
    def test_unreadable_files_are_reported_without_a_document(self) -> None:
        drive = _drive(
            _Item("ok.txt", b"Readable content."),
            _Item("broken.docx", _BROKEN),
            _Item("broken.pptx", _BROKEN),
            _Item("nodownload.txt", None),
        )
        failed: Dict[str, str] = {}
        docs = _load_items_manual_traversal(drive, failed_sources=failed)
        self.assertEqual(_sources(docs), [f"{_SITE}/ok.txt"])
        self.assertEqual(
            set(failed), {f"{_SITE}/broken.docx", f"{_SITE}/broken.pptx", f"{_SITE}/nodownload.txt"},
        )

    def test_unsupported_file_type_is_not_a_failure(self) -> None:
        item = _Item("video.zip", b"PK\x03\x04\xff\xfe\x00\x81")
        failed: Dict[str, str] = {}
        with patch(
            "learn2rag.importer.loaders.sharepoint_loader.TextLoader", side_effect=RuntimeError("no text"),
        ):
            self.assertEqual(_load_items_manual_traversal(_drive(item), failed_sources=failed), [])
        self.assertEqual(failed, {})

    def test_retry_sources_ignore_the_since_filter(self) -> None:
        unchanged = _Item("unchanged.txt", b"Unchanged content.", modified=_OLD)
        retry = _Item("retry.txt", b"Now readable content.", modified=_OLD)
        docs = _load_items_manual_traversal(
            _drive(unchanged, retry), since=_LAST_IMPORT, retry_sources={retry.web_url: "error"},
        )
        self.assertEqual(_sources(docs), [retry.web_url])
        self.assertEqual(unchanged.download_count, 0)

    def test_images_are_neither_loaded_nor_listed(self) -> None:
        image, text = _Item("photo.PNG", b"\x89PNG"), _Item("a.txt", b"Some content.")
        failed: Dict[str, str] = {}
        docs = _load_items_manual_traversal(_drive(image, text), failed_sources=failed)
        self.assertEqual(_sources(docs), [text.web_url])
        self.assertEqual(image.download_count, 0)
        self.assertEqual(failed, {})
        # not listed, so that the delta import deletes placeholders of earlier versions
        self.assertEqual(_list_items_web_urls(_drive(image, text)), [text.web_url])


class SharePointFolderErrorTestCase(unittest.TestCase):
    def _both(self, drive: _Drive, folder_id: Optional[str] = None) -> List[Any]:
        """Run both traversals (loading and ID listing) and return their results or errors."""
        results: List[Any] = []
        runs: List[Callable[[], List[str]]] = [
            lambda: _sources(_load_items_manual_traversal(drive, folder_id=folder_id)),
            lambda: _list_items_web_urls(drive, folder_id=folder_id),
        ]
        for run in runs:
            try:
                results.append(run())
            except (LoaderAccessError, LoaderProcessingError) as e:
                results.append(type(e))
        return results

    def test_existing_folder_that_cannot_be_listed(self) -> None:
        text = _Item("a.txt", b"Some content.")
        for get_status in (None, 403, 503):  # the parent listing already proved that it exists
            sub = _Folder("sub", text, list_status=403, get_status=get_status)
            self.assertEqual(self._both(_drive(sub)), [LoaderProcessingError] * 2)
        self.assertEqual(self._both(_Drive(_Folder("root", text, list_status=500))), [LoaderProcessingError] * 2)
        start = _Folder("start", text, list_status=403)
        self.assertEqual(self._both(_drive(start), "start"), [LoaderProcessingError] * 2)

    def test_deleted_subfolder_is_gone(self) -> None:
        text = _Item("a.txt", b"Some content.")
        drive = _drive(_Folder("sub", list_status=404, get_status=404), text)
        self.assertEqual(self._both(drive), [[text.web_url]] * 2)

    def test_missing_or_unreachable_start_folder_is_an_access_error(self) -> None:
        self.assertEqual(self._both(_drive(), "missing"), [LoaderAccessError] * 2)
        self.assertEqual(self._both(_drive(_Folder("x", get_status=503)), "x"), [LoaderAccessError] * 2)

    def test_public_functions_keep_the_error_type(self) -> None:
        args: Dict[str, Any] = dict(client_id="c", client_secret="s", document_library_id="d", tenant_id="t", recursive=True)
        drive = _drive(_Folder("sub", list_status=403))
        module = "learn2rag.importer.loaders.sharepoint_loader"
        with patch(f"{module}.Account") as account, patch(f"{module}._authenticate_directly_with_o365"):
            # spec: only attributes that a real O365 Site has
            for getter in ("get_site", "get_root_site"):
                site = MagicMock(spec=Site)
                site.get_document_library.return_value = drive
                getattr(account.return_value.sharepoint.return_value, getter).return_value = site
            for site_id in (None, "site"):
                for function in (load_from_sharepoint, get_all_sharepoint_document_ids):
                    with self.assertRaises(LoaderProcessingError):
                        function(**args, site_id=site_id)
                    with self.assertRaises(LoaderAccessError):
                        function(**args, site_id=site_id, folder_id="missing")


class SharePointFolderPathTestCase(unittest.TestCase):
    def _sources(self, drive: _Drive, **config: Any) -> List[List[str]]:
        """Sources found by loading and by the ID listing, which must always agree."""
        args: Dict[str, Any] = dict(
            client_id="c", client_secret="s", document_library_id="d", tenant_id="t", recursive=True, **config,
        )
        module = "learn2rag.importer.loaders.sharepoint_loader"
        with patch(f"{module}.Account") as account, patch(f"{module}._authenticate_directly_with_o365"):
            site = account.return_value.sharepoint.return_value.get_root_site.return_value
            site.get_document_library.return_value = drive
            return [sorted(_sources(load_from_sharepoint(**args))), sorted(get_all_sharepoint_document_ids(**args))]

    def test_only_the_given_folder_is_imported(self) -> None:
        root, general, policy = (_Item(f"{name}.txt", b"Some content.") for name in ("root", "general", "policy"))
        drive = _drive(root, _Folder("General", general, _Folder("Policies", policy)), _Folder("Other"))
        everything = sorted(item.web_url for item in (root, general, policy))
        for config, expected in (
            ({"folder_path": "/General"}, sorted([general.web_url, policy.web_url])),
            ({"folder_path": "general/Policies/"}, [policy.web_url]),
            ({"folder_path": "/General", "folder_id": "Policies"}, [policy.web_url]),
            ({"folder_path": "/"}, everything),
            ({"folder_path": ""}, everything),
        ):
            with self.subTest(config):
                self.assertEqual(self._sources(drive, **config), [expected] * 2)

    def test_errors_on_the_path(self) -> None:
        locked = _drive(_Folder("General", list_status=403))
        with self.assertRaises(LoaderAccessError):
            self._sources(_drive(_Folder("General")), folder_path="/General/Missing")
        with self.assertRaises(LoaderProcessingError):
            self._sources(locked, folder_path="/General/Policies")


class _StoreTestCase(unittest.TestCase):
    """Runs imports with the vector store functions mocked."""

    def setUp(self) -> None:
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="learn2rag_unreadable_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.state = ImportState(str(self.tmp / "state" / "import_state.json"))
        self.get_documents = self._patch("get_documents")
        self.delete = self._patch("delete_documents")
        self.update = self._patch("update_documents")
        self.index = self._patch("index")

    def _patch(self, name: str) -> MagicMock:
        patcher = patch(f"{_PL}.{name}")
        self.addCleanup(patcher.stop)
        return patcher.start()

    def deleted(self) -> List[str]:
        return [source for call in self.delete.call_args_list for source in call.args[1]]


class _SharePointRunTestCase(_StoreTestCase):
    entry: Dict[str, Any] = {
        "loader_type": "SharepointLoader", "loader_id": "sp", "client_id": "c", "client_secret": "s",
        "document_library_id": "d", "tenant_id": "t",
    }

    def _run(self, *items: Any, delta: bool = True) -> ImportProgress:
        drive = _drive(*items)

        def load(**kwargs: Any) -> List[Document]:
            return _load_items_manual_traversal(
                drive, loader_id="sp", since=kwargs.get("since"),
                failed_sources=kwargs["failed_sources"], retry_sources=kwargs.get("retry_sources", ()),
                failed_folders=kwargs["failed_folders"],
            )

        progress = ImportProgress(total_loaders=1)
        with patch(f"{_PL}.load_from_sharepoint", side_effect=load), patch(
            f"{_PL}.get_all_sharepoint_document_ids",
            side_effect=lambda **kwargs: _list_items_web_urls(drive, failed_folders=kwargs["failed_folders"]),
        ):
            run = process_delta_imports if delta else process_configuration_entries
            run([self.entry], _USER_CONFIG, {}, import_state=self.state, progress=progress)
        return progress


class SharePointImportTestCase(_SharePointRunTestCase):
    def test_two_pass_delta_keeps_reports_and_retries(self) -> None:
        self.state.begin_run("sp", "initial", started_at=_LAST_IMPORT)
        self.state.finish_run("sp", RunStats(added=1), document_count=1)
        url = f"{_SITE}/report.docx"
        self.get_documents.return_value = {url: "old"}

        with self.assertLogs("status", "INFO") as logs:
            progress = self._run(_Item("report.docx", _BROKEN))
        self.assertEqual(self.deleted(), [])
        self.assertEqual(progress.failed_document_count, 1)
        self.assertTrue(any("not readable" in line and url in line for line in logs.output))
        self.assertEqual(set(self.state.get_failed_sources("sp")), {url})
        last_run = self.state.get_last_run("sp")
        assert last_run is not None
        self.assertEqual((last_run["status"], last_run["failed"], last_run["unchanged"]), ("success", 1, 1))

        # The file has not been modified since the watermark, but is loaded again
        with patch(
            "learn2rag.importer.loaders.sharepoint_loader._parse_file",
            return_value=[Document(page_content="text", metadata={"source": url, "content_hash": "new"})],
        ):
            self._run(_Item("report.docx", b"fine"))
        self.assertEqual(self.deleted(), [url])
        self.assertEqual(_sources(self.index.call_args.args[0]), [url])
        self.assertEqual(self.state.get_failed_sources("sp"), {})

    def test_hash_comparison_keeps_unreadable_and_deletes_gone(self) -> None:
        # No watermark yet, but documents in the store: full load with hash comparison
        self.get_documents.return_value = {f"{_SITE}/report.docx": "old", f"{_SITE}/gone.docx": "old"}
        self._run(_Item("report.docx", _BROKEN))
        self.assertEqual(self.deleted(), [f"{_SITE}/gone.docx"])
        self.update.assert_not_called()
        self.assertEqual(self.state.get_document_count("sp"), 1)

    def test_full_import_records_failure_for_the_next_delta(self) -> None:
        self.get_documents.return_value = {}
        self._run(_Item("report.docx", _BROKEN), delta=False)
        self.assertEqual(self.index.call_args.args[0], [])
        self.assertEqual(set(self.state.get_failed_sources("sp")), {f"{_SITE}/report.docx"})


class SharePointLockedSubfolderTestCase(_SharePointRunTestCase):
    locked_url = f"{_SITE}/locked"

    def setUp(self) -> None:
        super().setUp()
        self.inside = _Item("inside.txt", b"Changed while locked.")
        self.earlier = _Item("earlier.txt", b"Unmodified, but failed earlier.", modified=_OLD)
        self.locked = _Folder("locked", list_status=403)
        self.unlocked = _Folder("locked", self.inside, self.earlier)
        self.new = _Item("new.txt", b"New content.")
        self.get_documents.return_value = {self.inside.web_url: "old", f"{_SITE}/gone.txt": "old"}

    def test_delta_imports_the_rest_and_catches_up_later(self) -> None:
        self.state.begin_run("sp", "initial", started_at=_LAST_IMPORT)
        self.state.finish_run("sp", RunStats(added=2), 2, failed_sources={self.earlier.web_url: "error"})

        with self.assertLogs("status", "INFO") as logs:
            progress = self._run(self.locked, self.new)
        self.assertTrue(any("not listable" in line and self.locked_url in line for line in logs.output))
        self.assertEqual(progress.failed_folder_count, 1)
        self.assertEqual(_sources(self.index.call_args.args[0]), [self.new.web_url])
        self.assertEqual(self.deleted(), [self.new.web_url])  # only delete-before-reindex
        self.assertEqual(set(self.state.get_failed_folders("sp")), {self.locked_url})
        self.assertEqual(set(self.state.get_failed_sources("sp")), {self.earlier.web_url})
        self.assertEqual(self.state.get_last_import_time("sp"), _LAST_IMPORT)
        last_success = self.state.get_last_success_time("sp")
        assert last_success is not None
        self.assertGreater(last_success, _LAST_IMPORT)
        self.assertEqual(self.state.get_consecutive_failures("sp"), 0)

        self.delete.reset_mock()
        self._run(self.unlocked, self.new)
        loaded = {self.inside.web_url, self.earlier.web_url, self.new.web_url}
        self.assertEqual(set(_sources(self.index.call_args.args[0])), loaded)
        self.assertEqual(set(self.deleted()), loaded | {f"{_SITE}/gone.txt"})
        self.assertEqual(self.state.get_failed_folders("sp"), {})
        self.assertEqual(self.state.get_failed_sources("sp"), {})
        self.assertGreater(self.state.get_last_import_time("sp") or _OLD, _LAST_IMPORT)

    def test_hash_comparison_deletes_nothing_while_locked(self) -> None:
        self._run(self.locked, self.new)
        self.assertEqual(self.deleted(), [])
        self.assertEqual(_sources(self.update.call_args.args[1]), [self.new.web_url])
        self.assertEqual(self.state.get_document_count("sp"), 3)
        self._run(self.unlocked, self.new)
        self.assertEqual(self.deleted(), [f"{_SITE}/gone.txt"])

    def test_full_import_reports_the_folder(self) -> None:
        self._run(self.locked, self.new, delta=False)
        self.assertEqual(_sources(self.index.call_args.args[0]), [self.new.web_url])
        self.assertEqual(set(self.state.get_failed_folders("sp")), {self.locked_url})
        self.assertIsNone(self.state.get_last_import_time("sp"))


class SharePointPurgeTestCase(_SharePointRunTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.purge = self._patch("delete_collection")
        self.get_documents.return_value = {f"{_SITE}/a.txt": "old"}
        self.state.begin_run("sp", "initial", started_at=_LAST_IMPORT)
        self.state.finish_run("sp", RunStats(added=1), document_count=1)

    def _fail(self, error: Exception, times: int) -> None:
        for _ in range(times):
            with patch(f"{_PL}.get_all_sharepoint_document_ids", side_effect=error):
                process_delta_imports([self.entry], _USER_CONFIG, {}, import_state=self.state)

    def test_start_folder_that_cannot_be_listed_never_purges(self) -> None:
        for _ in range(7):
            with patch(f"{_PL}.load_from_sharepoint"), patch(
                f"{_PL}.get_all_sharepoint_document_ids",
                side_effect=lambda **_: _list_items_web_urls(_Drive(_Folder("root", list_status=403))),
            ):
                process_delta_imports([self.entry], _USER_CONFIG, {}, import_state=self.state)
        self.purge.assert_not_called()
        self.assertEqual(self.deleted(), [])
        self.assertEqual(self.state.get_consecutive_failures("sp"), 7)
        self.assertEqual(self.state.get_last_import_time("sp"), _LAST_IMPORT)
        # one later outage must not reach the threshold because of the earlier failures
        self._fail(LoaderAccessError("offline"), 1)
        self.purge.assert_not_called()

    def test_missing_folder_purges_after_five_failures(self) -> None:
        self._fail(LoaderAccessError("start folder does not exist"), 4)
        self.purge.assert_not_called()
        self._fail(LoaderAccessError("start folder does not exist"), 1)
        self.purge.assert_called_once()


class DirectoryTestCase(_StoreTestCase):
    def test_unreadable_files_keep_their_indexed_version(self) -> None:
        source_dir = self.tmp / "docs"
        source_dir.mkdir()
        (source_dir / "ok.txt").write_text("Readable content.", encoding="utf-8")
        (source_dir / "broken.docx").write_bytes(_BROKEN)
        (source_dir / "broken.pdf").write_bytes(b"not a pdf")
        broken = {str(source_dir / "broken.docx"), str(source_dir / "broken.pdf")}
        gone = str(source_dir / "gone.txt")

        failed: Dict[str, str] = {}
        docs = load_from_directory(str(source_dir), recursive=False, silent_errors=True, failed_sources=failed)
        self.assertEqual(_sources(docs), [str(source_dir / "ok.txt")])
        self.assertEqual(set(failed), broken)

        self.get_documents.return_value = {**{source: "old" for source in broken}, gone: "old"}
        process_delta_imports(
            [{"loader_type": "DirectoryLoader", "loader_id": "dir", "path": str(source_dir)}],
            _USER_CONFIG, {}, import_state=self.state,
        )
        self.assertEqual(self.deleted(), [gone])
        self.assertEqual(set(self.state.get_failed_sources("dir")), broken)


class HtmlCrawlTestCase(unittest.TestCase):
    base = "https://example.com"

    def _get(self, url: str, **_: Any) -> requests.Response:
        links = "".join(f'<a href="{h}">x</a>' for h in ("mailto:a@example.com", "/gone", "/error", "/parse", "/ok"))
        pages = {self.base: links, f"{self.base}/parse": '<p>PARSE</p><a href="/child">c</a>'}
        response = requests.Response()
        response.url = url
        response.status_code = {f"{self.base}/gone": 404, f"{self.base}/error": 503}.get(url, 200)
        response.encoding = "utf-8"
        response._content = f"<html><body><p>Page {url}</p>{pages.get(url, '')}</body></html>".encode()
        return response

    def test_broken_pages_are_reported_and_do_not_end_the_crawl(self) -> None:
        from langchain_community.document_loaders import UnstructuredHTMLLoader

        def loader(path: str) -> Any:
            if "PARSE" in pathlib.Path(path).read_text(encoding="utf-8"):
                raise RuntimeError("parser crash")
            return UnstructuredHTMLLoader(path)

        failed: Dict[str, str] = {}
        with patch("learn2rag.importer.loaders.html_loader.requests.get", side_effect=self._get), patch(
            "learn2rag.importer.loaders.html_loader.UnstructuredHTMLLoader", side_effect=loader,
        ):
            docs = load_html_content(self.base, depth=-1, failed_sources=failed)
        self.assertEqual(set(_sources(docs)), {self.base, f"{self.base}/ok", f"{self.base}/child"})
        self.assertEqual(set(failed), {f"{self.base}/error", f"{self.base}/parse"})


if __name__ == "__main__":
    unittest.main()
