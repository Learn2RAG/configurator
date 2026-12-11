"""Tests for per-loader run statistics in the import state (counts, duration, outcome)."""

import json
import pathlib
import shutil
import tempfile
import unittest
from datetime import datetime, timezone
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document

from ..utils.import_state import ImportState, RunStats

_USER_CONFIG: Dict[str, str] = {"collection_name": "test_collection"}
_OPT_CONFIG: Dict[str, Any] = {}
_PL = "learn2rag.importer.loaders.process_loaders"


def _doc(source: str, content_hash: str) -> Document:
    return Document(page_content="content", metadata={"source": source, "content_hash": content_hash})


class _TempStateMixin(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = tempfile.mkdtemp(prefix="learn2rag_import_stats_")
        self.state_path = pathlib.Path(self._dir) / "import_state.json"

    def tearDown(self) -> None:
        shutil.rmtree(self._dir, ignore_errors=True)

    def reload(self) -> ImportState:
        return ImportState(str(self.state_path))


class ImportStateRunTrackingTestCase(_TempStateMixin):
    def test_successful_run_records_stats_and_watermark(self) -> None:
        state = ImportState(str(self.state_path))
        start = datetime(2026, 12, 1, 8, 0, tzinfo=timezone.utc)
        state.begin_run("l1", "initial", started_at=start)
        state.finish_run("l1", RunStats(added=3), document_count=3)

        state = self.reload()
        self.assertEqual(state.get_last_import_time("l1"), start)
        self.assertEqual(state.get_document_count("l1"), 3)
        last_run = state.get_last_run("l1")
        assert last_run is not None
        self.assertEqual(last_run["status"], "success")
        self.assertEqual(last_run["mode"], "initial")
        self.assertEqual(last_run["added"], 3)
        self.assertEqual(last_run["started_at"], start.isoformat())
        self.assertIsNotNone(last_run["finished_at"])
        self.assertGreaterEqual(last_run["duration_seconds"], 0)
        self.assertEqual(state.get_last_successful_run("l1"), last_run)

    def test_failed_run_keeps_last_success_and_watermark(self) -> None:
        state = ImportState(str(self.state_path))
        first = datetime(2026, 12, 1, tzinfo=timezone.utc)
        state.begin_run("l1", "initial", started_at=first)
        state.finish_run("l1", RunStats(added=5), document_count=5)

        state.begin_run("l1", "delta")
        self.assertEqual(state.fail_run("l1", "ConnectionError: down"), 1)

        state = self.reload()
        self.assertEqual(state.get_last_import_time("l1"), first)
        self.assertEqual(state.get_document_count("l1"), 5)
        last_run = state.get_last_run("l1")
        last_ok = state.get_last_successful_run("l1")
        assert last_run is not None and last_ok is not None
        self.assertEqual(last_run["status"], "failed")
        self.assertEqual(last_run["mode"], "delta")
        self.assertEqual(last_run["error"], "ConnectionError: down")
        self.assertIsNotNone(last_run["duration_seconds"])
        self.assertEqual(last_ok["status"], "success")
        self.assertEqual(last_ok["added"], 5)
        self.assertEqual(state.get_consecutive_failures("l1"), 1)

    def test_interrupted_run_stays_running_on_disk(self) -> None:
        state = ImportState(str(self.state_path))
        state.begin_run("l1", "delta")
        # process dies here: no finish/fail call

        last_run = self.reload().get_last_run("l1")
        assert last_run is not None
        self.assertEqual(last_run["status"], "running")
        self.assertIsNone(last_run["finished_at"])

    def test_skipped_run_changes_neither_watermark_nor_failures(self) -> None:
        state = ImportState(str(self.state_path))
        first = datetime(2026, 12, 1, tzinfo=timezone.utc)
        state.begin_run("l1", "initial", started_at=first)
        state.finish_run("l1", RunStats(added=1), document_count=1)

        state.begin_run("l1", "delta")
        state.skip_run("l1", "source unavailable")

        state = self.reload()
        self.assertEqual(state.get_last_import_time("l1"), first)
        self.assertEqual(state.get_consecutive_failures("l1"), 0)
        last_run = state.get_last_run("l1")
        assert last_run is not None
        self.assertEqual(last_run["status"], "skipped")
        self.assertEqual(last_run["error"], "source unavailable")

    def test_finish_without_begin_raises(self) -> None:
        state = ImportState(str(self.state_path))
        with self.assertRaises(RuntimeError):
            state.finish_run("l1", RunStats())

    def test_legacy_state_file_is_readable(self) -> None:
        self.state_path.write_text(json.dumps({
            "old": {"last_import_timestamp": "2026-08-31T10:00:15+00:00", "consecutive_failures": 2},
        }), encoding="utf-8")
        state = self.reload()
        self.assertIsNotNone(state.get_last_import_time("old"))
        self.assertIsNone(state.get_last_run("old"))
        self.assertIsNone(state.get_document_count("old"))
        state.begin_run("old", "delta")
        state.finish_run("old", RunStats(unchanged=4), document_count=4)
        self.assertEqual(self.reload().get_consecutive_failures("old"), 0)

    def test_unknown_mode_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ImportState(str(self.state_path)).begin_run("l1", "sideways")


class DeltaStatsTestCase(unittest.TestCase):
    @patch(f"{_PL}.update_documents")
    @patch(f"{_PL}.delete_documents")
    def test_delta_by_source_returns_counts(self, _delete: MagicMock, _update: MagicMock) -> None:
        from ..loaders.process_loaders import _delta_by_source

        existing = {"unchanged": "u", "changed": "c_old", "deleted": "d"}
        docs = [_doc("unchanged", "u"), _doc("changed", "c_new"), _doc("new", "n")]
        stats = _delta_by_source(docs, existing, "l1", _USER_CONFIG, _OPT_CONFIG)
        self.assertEqual(stats, RunStats(added=1, changed=1, deleted=1, unchanged=1))

    @patch(f"{_PL}.index")
    @patch(f"{_PL}.delete_documents")
    def test_two_pass_delta_counts(self, _delete: MagicMock, _index: MagicMock) -> None:
        from ..loaders.process_loaders import _apply_two_pass_delta

        existing = {"a": "1", "b": "2", "gone": "3", "c": "4"}
        current_ids = {"a", "b", "c", "new"}
        changed_docs = [_doc("b", "2x"), _doc("new", "n"), _doc("new", "n")]  # duplicate source counts once
        stats, document_count = _apply_two_pass_delta(
            "Test", "l1", existing, current_ids, changed_docs, _USER_CONFIG, _OPT_CONFIG,
        )
        self.assertEqual(stats, RunStats(added=1, changed=1, deleted=1, unchanged=2))
        self.assertEqual(document_count, 4)  # a, b, c, new


class DeltaImportRecordsRunTestCase(_TempStateMixin):
    @patch(f"{_PL}.index")
    @patch(f"{_PL}.delete_documents")
    @patch(f"{_PL}.load_from_jira")
    @patch(f"{_PL}.get_all_jira_document_ids")
    @patch(f"{_PL}.get_documents")
    def test_jira_delta_records_stats_and_passes_progress(
        self,
        mock_get_documents: MagicMock,
        mock_ids: MagicMock,
        mock_load: MagicMock,
        _delete: MagicMock,
        mock_index: MagicMock,
    ) -> None:
        from ..loaders.process_loaders import process_delta_imports

        base = "https://jira.example.com/browse"
        mock_get_documents.return_value = {f"{base}/P-1": "h1", f"{base}/P-2": "h2", f"{base}/P-3": "h3"}
        mock_ids.return_value = [f"{base}/P-1", f"{base}/P-2", f"{base}/P-4"]
        mock_load.return_value = [_doc(f"{base}/P-2", "h2x"), _doc(f"{base}/P-4", "h4")]

        state = ImportState(str(self.state_path))
        state.begin_run("jira", "initial", started_at=datetime(2026, 12, 1, tzinfo=timezone.utc))
        state.finish_run("jira", RunStats(added=3), document_count=3)

        progress = MagicMock()
        process_delta_imports(
            config_entries=[{
                "loader_type": "JiraLoader", "loader_id": "jira",
                "base_url": "https://jira.example.com", "max_issues": 7,
            }],
            user_config=_USER_CONFIG, opt_config=_OPT_CONFIG,
            import_state=state, progress=progress,
        )

        kwargs = mock_load.call_args.kwargs
        self.assertIs(kwargs["progress"], progress)
        self.assertEqual(kwargs["max_issues"], 7)
        self.assertIsNotNone(kwargs["since"])
        self.assertIs(mock_index.call_args.kwargs["progress"], progress)
        progress.finish_loader.assert_called_once_with(2)

        state = self.reload()
        last_run = state.get_last_run("jira")
        assert last_run is not None
        self.assertEqual(last_run["status"], "success")
        self.assertEqual(last_run["mode"], "delta")
        self.assertEqual(
            {k: last_run[k] for k in ("added", "changed", "deleted", "unchanged")},
            {"added": 1, "changed": 1, "deleted": 1, "unchanged": 1},
        )
        self.assertEqual(state.get_document_count("jira"), 3)

    @patch(f"{_PL}.load_from_directory", side_effect=RuntimeError("disk on fire"))
    @patch(f"{_PL}.get_documents", return_value={"a": "1"})
    def test_failed_delta_run_is_recorded(self, _get: MagicMock, _load: MagicMock) -> None:
        from ..loaders.process_loaders import process_delta_imports

        state = ImportState(str(self.state_path))
        process_delta_imports(
            config_entries=[{"loader_type": "DirectoryLoader", "loader_id": "dir", "path": "/x"}],
            user_config=_USER_CONFIG, opt_config=_OPT_CONFIG, import_state=state,
        )
        last_run = self.reload().get_last_run("dir")
        assert last_run is not None
        self.assertEqual(last_run["status"], "failed")
        self.assertIn("disk on fire", last_run["error"])
        self.assertIsNone(self.reload().get_last_import_time("dir"))


class FullImportPerLoaderTestCase(_TempStateMixin):
    @patch(f"{_PL}.index")
    @patch(f"{_PL}.get_documents")
    @patch(f"{_PL}.load_html_content")
    @patch(f"{_PL}.load_from_directory")
    def test_full_import_indexes_each_loader_and_records_runs(
        self,
        mock_dir: MagicMock,
        mock_html: MagicMock,
        mock_get_documents: MagicMock,
        mock_index: MagicMock,
    ) -> None:
        from ..loaders.process_loaders import process_configuration_entries

        calls: List[str] = []

        def load_dir(*_: Any, **__: Any) -> List[Document]:
            calls.append("load_dir")
            return [_doc("a", "1"), _doc("b", "2b")]

        mock_dir.side_effect = load_dir
        mock_html.side_effect = RuntimeError("site down")
        mock_index.side_effect = lambda docs, *a, **k: calls.append(f"index:{len(docs)}")
        mock_get_documents.return_value = {"b": "2", "old": "9"}

        state = ImportState(str(self.state_path))
        docs, total = process_configuration_entries(
            [
                {"loader_type": "DirectoryLoader", "loader_id": "dir", "path": "/x"},
                {"loader_type": "HTMLLoader", "loader_id": "web", "url": "https://example.com"},
            ],
            user_config=_USER_CONFIG, opt_config=_OPT_CONFIG, import_state=state,
        )

        self.assertEqual(calls, ["load_dir", "index:2"])  # indexed before the next loader ran
        self.assertEqual(total, 2)
        self.assertEqual(docs, [])  # not collected by default

        state = self.reload()
        dir_run = state.get_last_run("dir")
        web_run = state.get_last_run("web")
        assert dir_run is not None and web_run is not None
        self.assertEqual(dir_run["status"], "success")
        self.assertEqual(dir_run["mode"], "full")
        self.assertEqual((dir_run["added"], dir_run["changed"], dir_run["deleted"]), (1, 1, 0))
        self.assertEqual(state.get_document_count("dir"), 3)  # a, b and the not-deleted "old"
        self.assertIsNotNone(state.get_last_import_time("dir"))
        self.assertEqual(web_run["status"], "failed")
        self.assertIsNone(state.get_last_import_time("web"))

    @patch(f"{_PL}.index")
    @patch(f"{_PL}.get_documents", return_value={})
    @patch(f"{_PL}.load_from_directory", return_value=[_doc("a", "1")])
    def test_collect_documents(self, *_: MagicMock) -> None:
        from ..loaders.process_loaders import process_configuration_entries

        docs, total = process_configuration_entries(
            [{"loader_type": "DirectoryLoader", "loader_id": "dir", "path": "/x"}],
            user_config=_USER_CONFIG, opt_config=_OPT_CONFIG,
            import_state=ImportState(str(self.state_path)), collect_documents=True,
        )
        self.assertEqual(total, 1)
        self.assertEqual([d.metadata["source"] for d in docs], ["a"])


if __name__ == "__main__":
    unittest.main()
