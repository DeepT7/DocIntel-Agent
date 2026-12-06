"""Image helpers + the ``list_images`` / ``inspect_image`` agent tools.

Ingestion writes the PNG to ``data/index/assets/images/<file_id>/`` and keeps an
``image_stub`` in Qdrant. No VLM runs at ingest; the text-only answer model has
two tools:

  ``list_images``    discover figures the context did not show (metadata only).
  ``inspect_image``  have a light VLM read one figure and return its text.
"""

from __future__ import annotations

import base64
import mimetypes
import re
from pathlib import Path

from pydantic import BaseModel, Field

from app.core.config import settings
from app.core.prompts import build_image_inspect_prompt
from app.core.scope import normalize_root
from app.ingestion.raw_assets import read_raw_image
from app.reasoning.generation import _describe_image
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
    lines.append("_(Call the `inspect_image` tool with this image id to read its content.)_")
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


def _image_stub_entries(
    images: list[dict],
    *,
    offset: int = 0,
    limit: int = 0,
    caption_chars: int = 160,
) -> list[dict]:
    """Compact ``{asset_id, caption, path}`` entries for the ``list_images`` tool.

    Captions are clipped: the tool is for discovery (id + a hint), and full
    captions would overflow ``max_output_chars`` and truncate the JSON mid-string.
    ``inspect_image`` sends the full caption to the VLM separately. Every image is
    reachable: ``offset``/``limit`` page through the full list instead of cutting
    it at a hard cap (``limit <= 0`` means "all remaining").
    """
    start = max(0, int(offset))
    stop = start + int(limit) if int(limit) > 0 else None
    entries: list[dict] = []
    for item in images[start:stop]:
        caption = str(item.get("caption") or "").strip()
        if len(caption) > caption_chars:
            caption = caption[:caption_chars].rstrip() + "…"
        entries.append(
            {
                "asset_id": item.get("image_id") or "",
                "caption": caption,
                "path": item.get("path") or item.get("file_name") or "",
            }
        )
    return entries


# --------------------------------------------------------------------------- #
# Agent tool: list_images() — discover figures on demand
# --------------------------------------------------------------------------- #
class ListImagesArgs(BaseModel):
    """Arguments for ``list_images`` (all optional)."""

    offset: int = Field(
        default=0,
        ge=0,
        description="Skip this many figures from the start of the list.",
    )
    limit: int = Field(
        default=0,
        ge=0,
        description=(
            "Maximum figures to return; 0 returns every remaining figure. "
            "Use offset/limit to page through a long list."
        ),
    )


@register_tool(
    "list_images",
    description=(
        "List the figures (charts, diagrams, screenshots) available in the "
        "selected documents, with each image id and caption. Metadata only: it "
        "does not read image pixels. Call it when the context does not show the "
        "figure you need, then call inspect_image with an id from the list. "
        "Long lists are paged with offset/limit; the reply reports the total and "
        "whether more figures remain."
    ),
    args_schema=ListImagesArgs,
    max_output_chars=6000,
)
def list_images_handler(args: ListImagesArgs, ctx: ToolContext) -> dict:
    """Handler for the registered ``list_images`` tool (no VLM, metadata only)."""
    try:
        images = available_images(
            ctx.scope_dir, paths=list(ctx.extra.get("doc_paths") or [])
        )
    except Exception as error:  # never crash the answer turn
        return {"error": f"{type(error).__name__}: {error}", "images": []}
    total = len(images)
    entries = _image_stub_entries(images, offset=args.offset, limit=args.limit)
    shown_end = args.offset + len(entries)
    remaining = max(0, total - shown_end)
    return {
        "count": len(entries),
        "total": total,
        "offset": args.offset,
        "remaining": remaining,
        "images": entries,
        "hint": (
            f"Call inspect_image with an asset_id above to read that figure. "
            f"{remaining} more figure(s) remain; call list_images with "
            f"offset={shown_end} to see them."
            if entries and remaining
            else "Call inspect_image with an asset_id above to read that figure."
            if entries
            else "No figures available in the selected documents."
        ),
    }


# --------------------------------------------------------------------------- #
# Agent tool: inspect_image(asset_id, question)
# --------------------------------------------------------------------------- #
class InspectImageArgs(BaseModel):
    """Arguments for ``inspect_image``.

    ``asset_id`` is the deterministic image id shown in an image stub
    (``<file_id>_<section>_p<n>``). ``question`` optionally focuses the reading
    on one detail instead of a general description.
    """

    asset_id: str = Field(
        ...,
        description="Image id from an image stub (e.g. '<32-hex>_s1_p0').",
    )
    question: str | None = Field(
        default=None,
        description=(
            "What to read from the image (e.g. 'the values on the y axis'). "
            "Omit for a general description of the chart, diagram or numbers."
        ),
    )


def _data_url(path: Path) -> str:
    """Base64 ``data:`` URL for a stored image (OpenRouter inline images)."""
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{payload}"


def _record_context(record: dict, question: str) -> str:
    """Caption/size/page context sent with the image to the VLM."""
    parts: list[str] = []
    caption = str(record.get("caption") or "").strip()
    if caption:
        parts.append(f"Caption: {caption[: settings.images.vision_context_chars]}")
    if record.get("page"):
        parts.append(f"Page: {record['page']}")
    width, height = record.get("width"), record.get("height")
    if width and height:
        parts.append(f"Size: {width}x{height}")
    if question.strip():
        parts.append(f"Focus: {question.strip()}")
    return "\n".join(parts)


@register_tool(
    "inspect_image",
    description=(
        "Read one stored figure (chart, diagram, table image, screenshot) with a "
        "vision model and return its content as text. Use it when the retrieved "
        "context points at an image stub whose visual content the question needs. "
        "Pass the image id from the stub and, optionally, what to read from it."
    ),
    args_schema=InspectImageArgs,
    max_output_chars=6000,
)
def inspect_image_handler(args: InspectImageArgs, ctx: ToolContext) -> dict:
    """Handler for the registered ``inspect_image`` tool."""
    record = view_image(args.asset_id, out_dir=ctx.assets_dir)
    if not record:
        return {
            "error": "Image not found or invalid id.",
            "asset_id": args.asset_id,
        }
    abs_path = str(record.get("abs_path") or "")
    if not abs_path:
        return {
            "error": "Stored image file is missing on disk.",
            "asset_id": args.asset_id,
            "image_path": record.get("image_path") or "",
        }
    try:
        data_url = _data_url(Path(abs_path))
        prompt = build_image_inspect_prompt(
            _record_context(record, args.question or ""),
            max_words=settings.images.vision_max_words,
        )
        description = _describe_image(data_url, prompt)
    except Exception as error:  # never crash the answer turn on a VLM failure
        return {
            "error": f"{type(error).__name__}: {error}",
            "asset_id": args.asset_id,
        }
    return {
        "asset_id": args.asset_id,
        "caption": record.get("caption") or "",
        "page": record.get("page"),
        "description": description,
    }
