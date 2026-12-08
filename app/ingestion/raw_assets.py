"""Raw asset storage for tables and images (stub chunks on disk, raw content by id)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from app.core.config import ASSETS_DIR
from app.ingestion.identity import file_id_for

TABLES_DIRNAME = "tables"
IMAGES_DIRNAME = "images"

# ``<file_id>_<section>_p<n>`` — the chunking image id; ``n`` indexes kept assets.
_IMAGE_CHUNK_ID_RE = re.compile(r"[0-9a-f]{32}_[A-Za-z0-9.\-]+_p(\d+)")


def tables_dir(out_dir: Path | None = None) -> Path:
    return Path(out_dir or ASSETS_DIR) / TABLES_DIRNAME


def images_dir(out_dir: Path | None = None) -> Path:
    return Path(out_dir or ASSETS_DIR) / IMAGES_DIRNAME


def table_manifest_path(file_id: str, out_dir: Path | None = None) -> Path:
    return tables_dir(out_dir) / f"{file_id}.json"


def image_manifest_path(file_id: str, out_dir: Path | None = None) -> Path:
    return images_dir(out_dir) / file_id / "manifest.json"


def table_id_for(file_id: str, section_id: str, index: int) -> str:
    return f"{file_id}_{section_id}_t{index}"


def image_id_for(file_id: str, section_id: str, index: int) -> str:
    return f"{file_id}_{section_id}_p{index}"


def save_tables(
    file_id: str,
    tables: list[dict],
    *,
    out_dir: Path | None = None,
) -> None:
    """Write the raw table manifest for one file (atomics replace)."""
    path = table_manifest_path(file_id, out_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps({"file_id": file_id, "tables": tables}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp.replace(path)


def load_tables(file_id: str, *, out_dir: Path | None = None) -> list[dict]:
    """Read back a file's raw tables (empty list when absent)."""
    path = table_manifest_path(file_id, out_dir)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    return data.get("tables") or []


def read_raw_table(table_id: str, *, out_dir: Path | None = None) -> dict | None:
    """Look up one raw table by its deterministic id (first 32 chars are the file_id)."""
    file_id = table_id[:32] if len(table_id) >= 32 else ""
    if not file_id:
        return None
    for table in load_tables(file_id, out_dir=out_dir):
        if table.get("table_id") == table_id:
            return table
    return None


def read_raw_image(
    image_id: str = "",
    image_path: str = "",
    *,
    out_dir: Path | None = None,
) -> dict | None:
    """Resolve one stored image to its metadata plus an absolute file path."""
    file_id = str(image_id)[:32] if len(str(image_id)) >= 32 else ""
    name = ""
    if not file_id and image_path:
        parts = Path(image_path).parts
        if len(parts) >= 3 and parts[0] == IMAGES_DIRNAME:
            file_id = parts[1]
            name = parts[-1]
    if not file_id:
        return None

    path = image_manifest_path(file_id, out_dir)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    assets = data.get("assets") or []
    # Chunk ids ``<file>_<section>_p<n>`` map ``n`` to the kept-asset index.
    ordinal = _IMAGE_CHUNK_ID_RE.fullmatch(str(image_id))
    for index, asset in enumerate(assets):
        if name and asset.get("file_name") == name:
            record = asset
        elif asset.get("asset_id") == image_id:
            record = asset
        elif ordinal and int(ordinal.group(1)) == index:
            record = asset
        else:
            continue
        record = dict(record)
        abs_path = Path(out_dir or ASSETS_DIR) / (record.get("image_path") or "")
        record["abs_path"] = str(abs_path) if abs_path.exists() else ""
        return record
    return None


def remove_raw_assets(rel_path: str, *, out_dir: Path | None = None) -> None:
    """Drop both the table manifest and the image directory for one document."""
    file_id = file_id_for(rel_path)
    table_manifest_path(file_id, out_dir).unlink(missing_ok=True)
    image_dir = images_dir(out_dir) / file_id
    if image_dir.exists():
        import shutil

        shutil.rmtree(image_dir, ignore_errors=True)