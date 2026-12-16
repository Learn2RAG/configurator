"""
progress.py

Description:
This module provides progress tracking for the import process.

Author: Kyrill Meyer
Institution: IFDT
Version: 0.0.3
Creation Date: June 29, 2026
Last Modified: December 16, 2026
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, Optional, List, Tuple


statusLogger = logging.getLogger("status")

# Unreadable documents or folders listed by name in one progress message; the import state has all of them
_MAX_LISTED_FAILURES = 5


def _format_duration(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _format_eta(processed: int, total: int, elapsed_seconds: float) -> Optional[str]:
    if processed <= 0 or total <= 0 or processed >= total:
        return None
    remaining = (elapsed_seconds / processed) * (total - processed)
    return _format_duration(remaining)


@dataclass
class ImportProgress:
    total_loaders: int
    mode: str = "full"
    started_at: float = field(default_factory=time.perf_counter)
    current_loader_index: Optional[int] = None
    current_loader_type: Optional[str] = None
    current_source: Optional[str] = None
    failed_loaders: List[Tuple[str, str]] = field(default_factory=list)
    failed_document_count: int = 0
    failed_folder_count: int = 0

    def elapsed_seconds(self) -> float:
        return time.perf_counter() - self.started_at

    def emit(
        self,
        phase: str,
        message: str,
        *,
        processed: Optional[int] = None,
        total: Optional[int] = None,
        loader_index: Optional[int] = None,
        loader_type: Optional[str] = None,
        source: Optional[str] = None,
    ) -> None:
        active_loader_index = loader_index if loader_index is not None else self.current_loader_index
        active_loader_type = loader_type if loader_type is not None else self.current_loader_type
        active_source = source if source is not None else self.current_source

        parts = [phase]
        if active_loader_index is not None and self.total_loaders > 0:
            parts.append(f"loader {active_loader_index}/{self.total_loaders}")
        if active_loader_type:
            parts.append(active_loader_type)
        if active_source:
            parts.append(active_source)
        parts.append(message)

        elapsed = self.elapsed_seconds()
        if processed is not None:
            progress_text = f"processed {processed}"
            if total is not None and total > 0:
                percentage = (processed / total) * 100
                progress_text = f"processed {processed}/{total} ({percentage:.1f}%)"
                eta = _format_eta(processed, total, elapsed)
                if eta:
                    progress_text += f" | eta {eta}"
            parts.append(progress_text)

        parts.append(f"elapsed {_format_duration(elapsed)}")
        statusLogger.info(" | ".join(parts))

    def start_import(self) -> None:
        self.emit("Phase 1/4 Init", f"Import started | mode {self.mode} | loaders {self.total_loaders}")

    def start_loader(self, loader_index: int, loader_type: str, source: str) -> None:
        self.current_loader_index = loader_index
        self.current_loader_type = loader_type
        self.current_source = source
        self.emit("Phase 2/4 Load", "Loader started")

    def finish_loader(self, document_count: int) -> None:
        self.emit("Phase 2/4 Load", f"Loader finished | documents {document_count}")

    def start_indexing(self, document_count: int) -> None:
        self.emit("Phase 3/4 Index", f"Indexing started | documents {document_count}")

    def record_loader_failure(self, loader_id: str, error: str) -> None:
        self.failed_loaders.append((loader_id, error))
        self.emit("Phase 2/4 Load", f"Loader failed | loader {loader_id} | error {error}", source=self.current_source)

    def record_failed_documents(self, failed_sources: Dict[str, str]) -> None:
        """Report documents that could not be read; the loader run itself still succeeds."""
        if not failed_sources:
            return
        self.failed_document_count += len(failed_sources)
        self._emit_failures("Documents not readable, index left unchanged", failed_sources)

    def record_failed_folders(self, failed_folders: Dict[str, str]) -> None:
        """Report folders that could not be listed; the loader run itself still succeeds."""
        if not failed_folders:
            return
        self.failed_folder_count += len(failed_folders)
        self._emit_failures("Folders not listable, no documents deleted in this run", failed_folders)

    def _emit_failures(self, message: str, failures: Dict[str, str]) -> None:
        listed = [f"{source} ({error})" for source, error in list(failures.items())[:_MAX_LISTED_FAILURES]]
        if len(failures) > len(listed):
            listed.append(f"and {len(failures) - len(listed)} more")
        self.emit("Phase 2/4 Load", f"{message} | count {len(failures)} | {', '.join(listed)}")

    def finish_import(self, total_documents: Optional[int] = None) -> None:
        details = "Import finished"
        if total_documents is not None:
            details += f" | documents {total_documents}"
        if self.failed_document_count:
            details += f" | unreadable documents {self.failed_document_count}"
        if self.failed_folder_count:
            details += f" | unreadable folders {self.failed_folder_count}"
        if self.failed_loaders:
            failures = ", ".join(f"{loader_id} ({error})" for loader_id, error in self.failed_loaders)
            details += f" | failed loaders {len(self.failed_loaders)} | {failures}"
        self.emit("Phase 4/4 Done", details)

    def fail_import(self, reason: str = "Import failed") -> None:
        self.emit("Phase 4/4 Done", reason)