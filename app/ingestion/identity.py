"""Stable identifiers for files and chunks."""

import hashlib
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def file_id_for(rel_path: str) -> str:
    return hashlib.md5(rel_path.encode("utf-8")).hexdigest()


def point_id_for(chunk_id: str) -> str:
    return str(uuid5(NAMESPACE_URL, chunk_id))
