"""Vision-model settings for ``inspect_image`` (separate from answer models)."""

from .base import OPENROUTER_BASE_URL, ConfigGroup, env_str

_DEFAULT_VISION_MODELS = (
    "google/gemini-2.5-flash,qwen/qwen2.5-vl-72b-instruct"
)


def _split_models(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


class ImageSettings(ConfigGroup):
    # Vision-capable models, tried in order.
    vision_models: list[str] = _split_models(
        env_str("DOCINTEL_IMAGE__VISION_MODELS", default=_DEFAULT_VISION_MODELS)
    )
    vision_base_url: str = OPENROUTER_BASE_URL
    # One description's output budget.
    vision_max_tokens: int = 700
    # Caption/context characters sent with the image.
    vision_context_chars: int = 1200
    # Soft cap on the description length, in words (told to the VLM in the prompt).
    vision_max_words: int = 250
    vision_timeout: int = 90
