"""Regression tests for the detached-terminal incident (EIO on stderr led to a Qdrant purge)."""
import io
import logging
import pathlib
import shutil
import tempfile
import unittest
from typing import Any, Dict
from unittest.mock import MagicMock, patch

from langchain_community.document_loaders import DirectoryLoader

from learn2rag.safe_streams import SafeStream
from ..loaders.directory_loader import load_from_directory
from ..loaders.errors import LoaderAccessError, LoaderProcessingError
from ..loaders.process_loaders import _purge_if_threshold_exceeded


class _BrokenTTY(io.StringIO):
    """Mimics stderr of a process whose controlling terminal was closed."""

    def write(self, s: str) -> int:
        raise OSError(5, "Input/output error")

    def flush(self) -> None:
        raise OSError(5, "Input/output error")


class _ClosedTerminal(_BrokenTTY):
    """Still reports a TTY, but every write fails (terminal closed after start)."""

    def isatty(self) -> bool:
        return True


class SafeStreamTestCase(unittest.TestCase):
    def test_write_and_flush_on_broken_stream_do_not_raise(self) -> None:
        stream = SafeStream(_BrokenTTY())
        self.assertEqual(stream.write("hello"), 5)
        stream.flush()
        stream.write("again")
        self.assertFalse(stream.isatty())

    def test_healthy_stream_is_passed_through(self) -> None:
        target = io.StringIO()
        stream = SafeStream(target)
        stream.write("hello")
        stream.flush()
        self.assertEqual(target.getvalue(), "hello")


class DirectoryLoaderErrorClassificationTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="learn2rag_failsafe_")
        (pathlib.Path(self.tmp) / "a.txt").write_text("content", encoding="utf-8")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_eio_while_directory_readable_is_processing_error(self) -> None:
        with patch(
            "learn2rag.importer.loaders.directory_loader.DirectoryLoader.load",
            side_effect=OSError(5, "Input/output error"),
        ):
            with self.assertRaises(LoaderProcessingError):
                load_from_directory(self.tmp, recursive=False, loader_id="dir")

    def test_loads_with_broken_stderr(self) -> None:
        with patch("sys.stderr", _BrokenTTY()):
            docs = load_from_directory(self.tmp, recursive=False, loader_id="dir")
        self.assertEqual(len(docs), 1)

    def test_progress_bar_on_closed_terminal_does_not_fail(self) -> None:
        """Progress bar is enabled (stderr claims to be a TTY), but writes fail with EIO."""
        # pytest's live logging (log_cli) re-installs its own sys.stderr on every log
        # record, which would undo the patch below; keep logging quiet for this call.
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        with patch("sys.stderr", _ClosedTerminal()), patch(
            "learn2rag.importer.loaders.directory_loader.DirectoryLoader",
            wraps=DirectoryLoader,
        ) as loader_cls:
            docs = load_from_directory(self.tmp, recursive=False, loader_id="dir")
        self.assertEqual(len(docs), 1)
        self.assertTrue(loader_cls.call_args_list[0].kwargs["show_progress"])


class PurgeGuardTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="learn2rag_failsafe_")
        self.state = MagicMock()
        self.state.get_consecutive_failures.return_value = 5
        self.cfg: Dict[str, Any] = {}

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _entry(self, path: str) -> Dict[str, Any]:
        return {"loader_type": "DirectoryLoader", "path": path, "failure_threshold": 5}

    @patch("learn2rag.importer.loaders.process_loaders.delete_collection")
    def test_no_purge_for_processing_error(self, delete_collection: MagicMock) -> None:
        _purge_if_threshold_exceeded(
            "id", self._entry("/definitely/not/here"), self.state, self.cfg, self.cfg,
            error=LoaderProcessingError("boom"),
        )
        delete_collection.assert_not_called()

    @patch("learn2rag.importer.loaders.process_loaders.delete_collection")
    def test_no_purge_while_local_source_still_readable(self, delete_collection: MagicMock) -> None:
        _purge_if_threshold_exceeded(
            "id", self._entry(self.tmp), self.state, self.cfg, self.cfg,
            error=LoaderAccessError("boom"),
        )
        delete_collection.assert_not_called()

    @patch("learn2rag.importer.loaders.process_loaders.delete_collection")
    def test_purge_when_source_really_gone(self, delete_collection: MagicMock) -> None:
        _purge_if_threshold_exceeded(
            "id", self._entry("/definitely/not/here"), self.state, self.cfg, self.cfg,
            error=LoaderAccessError("gone"),
        )
        delete_collection.assert_called_once_with("id", self.cfg, self.cfg)

    @patch("learn2rag.importer.loaders.process_loaders.delete_collection")
    def test_no_purge_below_threshold(self, delete_collection: MagicMock) -> None:
        self.state.get_consecutive_failures.return_value = 4
        _purge_if_threshold_exceeded(
            "id", self._entry("/definitely/not/here"), self.state, self.cfg, self.cfg,
            error=LoaderAccessError("gone"),
        )
        delete_collection.assert_not_called()


if __name__ == "__main__":
    unittest.main()
