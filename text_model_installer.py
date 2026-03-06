import re
from typing import List

try:
    from .batch_model_installer import _models_root_default, _install_single
except ImportError:
    from batch_model_installer import _models_root_default, _install_single


def extract_hf_urls(text: str) -> List[str]:
    """Extract all Hugging Face download URLs from free-form text / markdown.

    Matches patterns like:
      https://huggingface.co/<org>/<repo>/resolve/main/<path>
      https://huggingface.co/<org>/<repo>/blob/main/<path>
    Also strips surrounding parentheses and markdown link syntax.
    """
    # Match HF URLs — capture them even inside markdown [text](url)
    pattern = r'https?://huggingface\.co/[^\s\)\]\"\'><]+'
    urls = re.findall(pattern, text)

    # Deduplicate while preserving order
    seen = set()
    unique: List[str] = []
    for url in urls:
        # Clean trailing punctuation that might have been grabbed
        url = url.rstrip(".,;:!?")
        if url not in seen:
            seen.add(url)
            unique.append(url)

    return unique


class HFTextModelInstaller:
    """ComfyUI node: paste markdown / text containing HF links and download all models."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "placeholder": "Paste markdown or text containing Hugging Face model links…",
                }),
            },
            "optional": {
                "models_root_override": ("STRING", {"multiline": False, "default": ""}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status",)
    FUNCTION = "install_from_text"
    CATEGORY = "utils"

    def install_from_text(self, text: str, models_root_override: str = ""):
        import os

        models_root = models_root_override.strip() or _models_root_default()
        if not os.path.isdir(models_root):
            os.makedirs(models_root, exist_ok=True)

        urls = extract_hf_urls(text)

        if not urls:
            return ("⚠️ No Hugging Face URLs found in the provided text.",)

        results: List[str] = []
        success_count = 0
        fail_count = 0

        for url in urls:
            try:
                status = _install_single(url, models_root)
                results.append(status)
                if status.startswith("✅"):
                    success_count += 1
                else:
                    fail_count += 1
            except Exception as e:
                fail_count += 1
                results.append(f"❌ Failed: {url} — {e}")

        header = (
            f"Parsed {len(urls)} link(s) from text — "
            f"{success_count} succeeded, {fail_count} failed"
        )
        return (header + "\n" + "\n".join(results),)
