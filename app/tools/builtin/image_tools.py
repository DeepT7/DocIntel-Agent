"""Image pipeline helpers + the ``view_image`` agent tool (Stage 1: disabled).

Ingestion keeps an ``image_stub`` (id + path + caption) in Qdrant and writes the
actual PNG to ``data/index/assets/images/<file_id>/``. Because no VLM is called at
ingest time, this module lets the answer step reach the stored image and its
metadata by id.

Pipeline helpers (deterministic, called by ``rag_graph``):
  ``hydrate_image_stubs`` — annotate retrieved stubs with the stored file path
  and metadata so the answer prompt can point at the figure.
  ``available_images``    — Document Card image manifest.

The ``view_image`` tool is registered with ``enabled=False``: its schema exists
and its handler works, but ``get_openai_tools()`` omits it until a VLM-backed
stage opts in. Flipping ``enabled=True`` here is the only change needed later.
"""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, Field

from app.core.scope import normalize_root
from app.ingestion.raw_assets import read_raw_image
from app.tools.base import ToolContext
from app.tools.registry import register_tool

# ``<md5 file_id>_<section id>_p<n>`` — the deterministic image id from chunking.
_IMAGE_ID_RE = re.compile(r"[0-9a-f]{32}_[A-Za-z0-9.\-]+_p\d+")


# --------------------------------------------------------------------------- #
# Pipeline helpers (deterministic)
# --------------------------------------------------------------------------- #
def view_image(
    image_id: str = "",
    image_path: str = "",
    *,
    out_dir: Path | None = None,
) -> dict | None:
    """Read a stored image by validated id or asset path."""
    value = (image_id or "").strip()
    if value and not _IMAGE_ID_RE.fullmatch(value):
        return None
    if not value and not (image_path or "").strip():
        return None
    try:
        return read_raw_image(value, image_path=(image_path or "").strip(), out_dir=out_dir)
    except Exception:
        return None


def _image_block(record: dict, caption: str) -> str:
    width = record.get("width")
    height = record.get("height")
    size = f" ({width}x{height})" if width and height else ""
    lines = [f"[Image available{size}: {record.get('abs_path') or record.get('image_path')}]"]
    if caption:
        lines.append(f"Caption: {caption}")
    if record.get("page"):
        lines.append(f"Page: {record['page']}")
    return "\n".join(lines)


def hydrate_image_stubs(
    chunks: list[dict],
    *,
    out_dir: Path | None = None,
) -> list[dict]:
    """Annotate every retrieved ``image_stub`` with its stored file + metadata.

    Only image chunks are touched; the stub text is extended (never replaced) so
    the caption and id stay visible even when the file cannot be resolved.
    """
    hydrated: list[dict] = []
    for chunk in chunks:
        if chunk.get("chunk_type") != "image_stub":
            hydrated.append(chunk)
            continue
        image_id = str(chunk.get("asset_id") or "").strip()
        image_path = str(chunk.get("asset_path") or "").strip()
        record = None
        try:
            record = read_raw_image(image_id, image_path=image_path, out_dir=out_dir)
        except Exception:
            record = None
        if not record:
            hydrated.append(chunk)
            continue
        caption = str(chunk.get("caption") or record.get("caption") or "").strip()
        copy = dict(chunk)
        base = str(chunk.get("text") or "").strip()
        block = _image_block(record, caption)
        copy["text"] = f"{base}\n\n{block}" if base else block
        copy["image_resolved"] = True
        copy["image_abs_path"] = record.get("abs_path") or ""
        copy["image_width"] = record.get("width")
        copy["image_height"] = record.get("height")
        hydrated.append(copy)
    return hydrated


def available_images(scope: str | None, paths: list[str] | None = None) -> list[dict]:
    """Image metadata from the Document Cards (RAM-cached, no Qdrant scroll)."""
    if not scope:
        return []
    from app.capabilities.registry import list_cards

    wanted = {path for path in (paths or []) if path} or None
    images: list[dict] = []
    seen: set[str] = set()
    for card in list_cards(normalize_root(scope)):
        path = card.get("path")
        if wanted and path not in wanted:
            continue
        for item in card.get("images") or []:
            image_id = item.get("image_id")
            if not image_id or image_id in seen:
                continue
            seen.add(image_id)
            images.append(
                {
                    "image_id": image_id,
                    "image_path": item.get("image_path") or "",
                    "caption": item.get("caption") or "",
                    "section_id": item.get("section_id") or "",
                    "path": path,
                    "file_name": card.get("file_name") or Path(path or "").name,
                }
            )
    return images


# --------------------------------------------------------------------------- #
# Agent tool: view_image(image_id | image_path) — registered, disabled
# --------------------------------------------------------------------------- #
class ViewImageArgs(BaseModel):
    """Arguments for ``view_image``; supply either the id or the asset path."""

    image_id: str = Field(
        default="", description="Deterministic image id from an image stub."
    )
    image_path: str = Field(
        default="", description="Asset path like 'images/<file_id>/<name>.png'."
    )


def view_image_handler(args: ViewImageArgs, ctx: ToolContext) -> dict:
    """Handler for the registered ``view_image`` tool."""
    record = view_image(
        args.image_id, args.image_path, out_dir=ctx.assets_dir
    )
    if not record:
        return {
            "error": "Image not found or invalid id/path.",
            "image_id": args.image_id,
            "image_path": args.image_path,
        }
    return {
        "image_id": record.get("asset_id") or args.image_id,
        "image_path": record.get("image_path") or args.image_path,
        "abs_path": record.get("abs_path") or "",
        "width": record.get("width"),
        "height": record.get("height"),
        "page": record.get("page"),
        "caption": record.get("caption") or "",
    }


register_tool(
    "view_image",
    description=(
        "Return one stored figure's file path and metadata (size, page, caption) "
        "by image id or asset path. Use it to point the user at a specific figure."
    ),
    args_schema=ViewImageArgs,
    # Stage 1: VLM-backed reading is not configured, so keep the schema but do
    # not advertise it to the LLM yet. Flip ``enabled`` when a VLM is available.
    enabled=False,
)(view_image_handler)
