"""Incremental indexing subsystem: scanner, metadata cache, worker, watcher, content."""

from app.indexing.content import read_content
from app.indexing.metadata import MetadataCache
from app.indexing.scanner import FileMeta, iter_files, scan_tree, snapshot
from app.indexing.worker import BackgroundIndexer, Change

__all__ = [
    "BackgroundIndexer",
    "Change",
    "FileMeta",
    "MetadataCache",
    "iter_files",
    "read_content",
    "scan_tree",
    "snapshot",
]
