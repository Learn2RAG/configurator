"""
import_state.py

Description:
    Manages the persistent per-loader import state: the delta watermark
    (last_import_timestamp), the consecutive-failure counter, and per-run
    statistics (document counts, duration, outcome).
    The state file (import_state.json) is stored next to the importer_config.json.

    State file format:
        {
            "loader_id": {
                "last_import_timestamp": "2026-04-27T10:00:00+00:00",
                "consecutive_failures": 0,
                "consecutive_access_failures": 0,
                "document_count": 1234,
                "failed_sources": {"https://.../broken.docx": "BadZipFile: ..."},
                "failed_folders": {"https://.../locked": "... could not be listed: ..."},
                "last_run": {
                    "mode": "delta",
                    "status": "success",
                    "started_at": "2026-04-27T10:00:00+00:00",
                    "finished_at": "2026-04-27T10:03:12+00:00",
                    "duration_seconds": 192.4,
                    "added": 3, "changed": 5, "deleted": 1, "unchanged": 1225, "failed": 1,
                    "error": null
                },
                "last_successful_run": { ... same shape as last_run ... }
            }
        }

    - ``last_import_timestamp`` is the delta watermark: the start time of the last
      *successful* run. Delta loaders use it as their ``since`` filter. It is never
      advanced by a failed or skipped run, nor by a run with ``failed_folders``.
    - ``consecutive_access_failures`` counts only failures in a row because the source was
      missing or unreachable. The purge threshold refers to this counter; any other
      outcome resets it.
    - ``last_run`` describes the most recent run whatever its outcome. Its status is
      ``running`` while a run is in progress; if the process dies, it stays
      ``running`` with ``finished_at = null``, which marks the run as interrupted.
    - ``last_successful_run`` is only written when a run succeeds.
    - ``document_count`` is the number of documents (distinct sources) in the store
      for this loader after the last successful run.
    - ``failed_sources`` lists the documents that could not be read in the last
      successful run, with the error. Their indexed version was kept, and loaders that
      filter by timestamp load them again in the next run even if they are unmodified.
    - ``failed_folders`` lists the folders that exist but could not be listed in the last
      successful run. Nothing was deleted in that run, and the watermark was not advanced,
      so that changes in these folders are found once they can be listed again.

Author: Kyrill Meyer
Institution: IFDT
Version: 0.0.4
Creation Date: April 27, 2026
Last Modified: December 16, 2026
"""

import json
import logging
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger("Learn2RAGImporter")

RUN_MODES = ("initial", "delta", "full")

STATUS_RUNNING = "running"
STATUS_SUCCESS = "success"
STATUS_FAILED = "failed"
STATUS_SKIPPED = "skipped"


@dataclass
class RunStats:
    """Per-run document counts, counted in distinct sources (documents), not chunks.

    ``failed`` documents (or folders) could not be read. If they were indexed before, that version
    was kept, so they are counted in ``unchanged`` as well.
    """

    added: int = 0
    changed: int = 0
    deleted: int = 0
    unchanged: int = 0
    failed: int = 0

    def to_dict(self) -> Dict[str, int]:
        return asdict(self)


class ImportState:
    """
    Manages import state per loader.

    Lifecycle of one loader run::

        state.begin_run(loader_id, "delta")      # persisted: last_run.status = "running"
        ...
        state.finish_run(loader_id, stats, document_count)   # success
        # or state.fail_run(loader_id, error)                  # failure
        # or state.skip_run(loader_id, reason)                 # skipped, nothing changed

    The delta watermark (``last_import_timestamp``) is only advanced by
    ``finish_run()``, so a failed import does not move it forward.
    """

    def __init__(self, state_file_path: str) -> None:
        """
        Initialise ImportState and load existing state from disk if present.

        Args:
            state_file_path (str): Absolute or relative path to the JSON state file
                                   (e.g. ``/data/import_state.json``).
        """
        self._path = Path(state_file_path)
        self._state: Dict[str, Any] = {}
        # loader_id -> (wall-clock start, monotonic start); in-memory only
        self._pending: Dict[str, Tuple[datetime, float]] = {}
        self._load()

    # ------------------------------------------------------------------
    # persistence
    # ------------------------------------------------------------------

    def _entry_for(self, loader_id: str) -> Dict[str, Any]:
        entry = self._state.setdefault(loader_id, {})
        if not isinstance(entry, dict):
            entry = {}
            self._state[loader_id] = entry
        entry.setdefault("last_import_timestamp", None)
        entry.setdefault("consecutive_failures", 0)
        return entry

    def _load(self) -> None:
        if self._path.exists():
            try:
                with self._path.open("r", encoding="utf-8") as f:
                    self._state = json.load(f)
                logger.debug("Import state loaded from %s", self._path)
            except (json.JSONDecodeError, OSError) as e:
                logger.debug("Could not load import state from %s: %s — starting fresh.", self._path, e)
                self._state = {}
        else:
            self._state = {}

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("w", encoding="utf-8") as f:
            json.dump(self._state, f, ensure_ascii=False, indent=2)
        logger.debug("Import state saved to %s", self._path)

    # ------------------------------------------------------------------
    # read access
    # ------------------------------------------------------------------

    def get_last_import_time(self, loader_id: str) -> Optional[datetime]:
        """
        Return the start timestamp of the last successful import for a loader.

        Args:
            loader_id (str): Unique loader identifier as defined in the importer config.

        Returns:
            Optional[datetime]: UTC-aware datetime of the last successful import start,
                                or ``None`` if no state exists for this loader.
        """
        entry = self._state.get(loader_id)
        if not entry:
            return None
        ts_str = entry.get("last_import_timestamp")
        if not ts_str:
            return None
        try:
            dt = datetime.fromisoformat(ts_str)
            # If no timezone info is present, treat as UTC
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except ValueError as e:
            logger.warning("Invalid timestamp for loader_id=%s: %s", loader_id, e)
            return None

    def get_last_run(self, loader_id: str) -> Optional[Dict[str, Any]]:
        """Return the record of the most recent run (any outcome), or ``None``."""
        entry = self._state.get(loader_id)
        return entry.get("last_run") if isinstance(entry, dict) else None

    def get_last_successful_run(self, loader_id: str) -> Optional[Dict[str, Any]]:
        """Return the record of the most recent successful run, or ``None``."""
        entry = self._state.get(loader_id)
        return entry.get("last_successful_run") if isinstance(entry, dict) else None

    def get_document_count(self, loader_id: str) -> Optional[int]:
        """Return the number of documents in the store after the last successful run."""
        entry = self._state.get(loader_id)
        if not isinstance(entry, dict):
            return None
        value = entry.get("document_count")
        return value if isinstance(value, int) else None

    def get_failed_sources(self, loader_id: str) -> Dict[str, str]:
        """Return ``{source: error}`` of the documents that could not be read in the last successful run."""
        entry = self._state.get(loader_id)
        value = entry.get("failed_sources") if isinstance(entry, dict) else None
        return dict(value) if isinstance(value, dict) else {}

    def get_failed_folders(self, loader_id: str) -> Dict[str, str]:
        """Return ``{folder: error}`` of the folders that could not be listed in the last successful run."""
        entry = self._state.get(loader_id)
        value = entry.get("failed_folders") if isinstance(entry, dict) else None
        return dict(value) if isinstance(value, dict) else {}

    def get_last_success_time(self, loader_id: str) -> Optional[datetime]:
        """
        Return the start time of the last successful run, for display.

        Unlike the watermark (``get_last_import_time()``) this includes runs in which
        some folders could not be listed.
        """
        started_at = (self.get_last_successful_run(loader_id) or {}).get("started_at")
        if not started_at:
            return self.get_last_import_time(loader_id)  # state written before runs were recorded
        return datetime.fromisoformat(started_at)

    def get_consecutive_failures(self, loader_id: str) -> int:
        """Return the number of consecutive failed imports for a loader."""
        entry = self._entry_for(loader_id)
        value = entry.get("consecutive_failures", 0)
        try:
            return int(value)
        except (TypeError, ValueError):
            return 0

    def get_consecutive_access_failures(self, loader_id: str) -> int:
        """Return how many runs in a row failed because the source was missing or unreachable."""
        entry = self._state.get(loader_id)
        value = entry.get("consecutive_access_failures") if isinstance(entry, dict) else None
        return value if isinstance(value, int) else 0

    # ------------------------------------------------------------------
    # run lifecycle
    # ------------------------------------------------------------------

    def begin_run(self, loader_id: str, mode: str, started_at: Optional[datetime] = None) -> datetime:
        """
        Mark the start of a run and persist ``last_run`` with status ``running``.

        The start time becomes the new delta watermark once ``finish_run()`` is called.

        Args:
            loader_id (str): Unique loader identifier.
            mode (str): ``"initial"``, ``"delta"`` or ``"full"``.
            started_at (Optional[datetime]): UTC-aware start time; defaults to now.

        Returns:
            datetime: The recorded start time.
        """
        if mode not in RUN_MODES:
            raise ValueError(f"Unknown run mode '{mode}', expected one of {RUN_MODES}")
        start = started_at or datetime.now(timezone.utc)
        self._pending[loader_id] = (start, time.monotonic())
        entry = self._entry_for(loader_id)
        entry["last_run"] = {
            "mode": mode,
            "status": STATUS_RUNNING,
            "started_at": start.isoformat(),
            "finished_at": None,
            "duration_seconds": None,
            **RunStats().to_dict(),
            "error": None,
        }
        self._save()
        logger.debug("Import run started for loader_id=%s (mode=%s, start=%s)", loader_id, mode, start.isoformat())
        return start

    def set_run_mode(self, loader_id: str, mode: str) -> None:
        """Correct the mode of the running run (e.g. once ``initial`` vs ``delta`` is known)."""
        if mode not in RUN_MODES:
            raise ValueError(f"Unknown run mode '{mode}', expected one of {RUN_MODES}")
        last_run = self.get_last_run(loader_id)
        if last_run is not None and last_run.get("status") == STATUS_RUNNING:
            last_run["mode"] = mode
            self._save()

    def _close_run(
        self,
        loader_id: str,
        status: str,
        stats: Optional[RunStats],
        error: Optional[str],
    ) -> Tuple[Dict[str, Any], Optional[datetime]]:
        """Fill in the end of ``last_run`` and return it plus the recorded start time."""
        entry = self._entry_for(loader_id)
        pending = self._pending.pop(loader_id, None)
        finished = datetime.now(timezone.utc)
        last_run = entry.get("last_run")
        if not isinstance(last_run, dict):
            # begin_run() was not called (should not happen); build a minimal record
            last_run = {"mode": "full", "started_at": None}
        if pending is not None:
            start, start_monotonic = pending
            last_run["started_at"] = start.isoformat()
            last_run["duration_seconds"] = round(time.monotonic() - start_monotonic, 3)
        else:
            start = None
            last_run.setdefault("duration_seconds", None)
        last_run["status"] = status
        last_run["finished_at"] = finished.isoformat()
        last_run.update((stats or RunStats()).to_dict())
        last_run["error"] = error
        entry["last_run"] = last_run
        return last_run, start

    def finish_run(
        self,
        loader_id: str,
        stats: RunStats,
        document_count: Optional[int] = None,
        failed_sources: Optional[Dict[str, str]] = None,
        failed_folders: Optional[Dict[str, str]] = None,
    ) -> None:
        """
        Record a successful run: advance the delta watermark to the run's start time
        (unless there are ``failed_folders``), reset the failure counter, and store the
        run statistics.

        Args:
            loader_id (str): Unique loader identifier.
            stats (RunStats): Added/changed/deleted/unchanged counts of this run.
            document_count (Optional[int]): Documents in the store for this loader
                                            after the run, if known.
            failed_sources (Optional[Dict[str, str]]): ``{source: error}`` of documents that
                                            could not be read; replaces the previous list.
            failed_folders (Optional[Dict[str, str]]): ``{folder: error}`` of folders that exist
                                            but could not be listed; replaces the previous list.
        """
        if loader_id not in self._pending:
            raise RuntimeError(f"finish_run() called for loader_id='{loader_id}' without prior begin_run()")
        failed_sources = dict(failed_sources or {})
        failed_folders = dict(failed_folders or {})
        stats = replace(stats, failed=len(failed_sources) + len(failed_folders))
        last_run, start = self._close_run(loader_id, STATUS_SUCCESS, stats, None)
        entry = self._entry_for(loader_id)
        assert start is not None
        if not failed_folders:
            entry["last_import_timestamp"] = start.isoformat()
        entry["consecutive_failures"] = 0
        entry["consecutive_access_failures"] = 0
        entry["last_successful_run"] = dict(last_run)
        entry["failed_sources"] = failed_sources
        entry["failed_folders"] = failed_folders
        if document_count is not None:
            entry["document_count"] = document_count
        self._save()
        logger.info(
            "Import run succeeded for loader_id=%s (start=%s, duration=%ss, added=%s, changed=%s, deleted=%s, unchanged=%s, failed=%s)",
            loader_id, start.isoformat(), last_run.get("duration_seconds"),
            stats.added, stats.changed, stats.deleted, stats.unchanged, stats.failed,
        )

    def fail_run(
        self, loader_id: str, error: str, stats: Optional[RunStats] = None, access_error: bool = False,
    ) -> int:
        """
        Record a failed run and increment the consecutive-failure counter.

        The delta watermark and ``last_successful_run`` are left untouched.

        Args:
            loader_id (str): Unique loader identifier.
            error (str): Error message to store with the run.
            stats (Optional[RunStats]): Changes already applied before the failure, if known.
            access_error (bool): The source was missing or unreachable.

        Returns:
            int: The new consecutive-failure count.
        """
        self._close_run(loader_id, STATUS_FAILED, stats, error)
        entry = self._entry_for(loader_id)
        count = self.get_consecutive_failures(loader_id) + 1
        entry["consecutive_failures"] = count
        entry["consecutive_access_failures"] = (
            self.get_consecutive_access_failures(loader_id) + 1 if access_error else 0
        )
        self._save()
        logger.info("Import failure recorded for loader_id=%s (consecutive_failures=%s)", loader_id, count)
        return count

    def skip_run(self, loader_id: str, reason: str) -> None:
        """
        Record a run that was skipped without changing the store (e.g. source
        temporarily unavailable). Neither the watermark nor the failure counter change.
        """
        self._close_run(loader_id, STATUS_SKIPPED, None, reason)
        self._save()
        logger.info("Import run skipped for loader_id=%s: %s", loader_id, reason)

    def reset_failures(self, loader_id: str) -> None:
        """Reset the consecutive failure counter for a loader and persist the state."""
        entry = self._entry_for(loader_id)
        entry["consecutive_failures"] = 0
        entry["consecutive_access_failures"] = 0
        self._save()
