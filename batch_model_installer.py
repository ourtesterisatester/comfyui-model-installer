import os
import re
import shutil
from typing import Tuple, List

from huggingface_hub import hf_hub_download


def _models_root_default() -> str:
    # Try common ComfyUI layouts first.
    candidates = [
        os.environ.get("COMFYUI_MODELS_DIR", "").strip(),
        "/workspace/ComfyUI/models",
        "/workspace/comfyui/models",
        "/ComfyUI/models",
    ]
    for c in candidates:
        if c and os.path.isdir(c):
            return c
    # Fallback: try to find a sibling 'models' folder relative to this file.
    here = os.path.dirname(os.path.abspath(__file__))
    # custom_nodes/<this_repo>
    # -> ../../models
    maybe = os.path.normpath(os.path.join(here, "..", "..", "models"))
    return maybe


def detect_category(hf_path: str) -> str:
    p = hf_path.lstrip("./")
    p = p.replace("split_files/", "")

    # Folder mapping (extend as needed)
    if p.startswith(("diffusion_models/", "checkpoints/")):
        return "diffusion_models"
    if p.startswith("loras/"):
        return "loras"
    if p.startswith("text_encoders/"):
        return "text_encoders"
    if p.startswith("vae/"):
        return "vae"
    if p.startswith("audio_encoders/"):
        return "audio_encoders"
    if p.startswith("controlnet/"):
        return "controlnet"
    if p.startswith(("clip_vision/", "clip_vision_models/")):
        return "clip_vision"
    if p.startswith("embeddings/"):
        return "embeddings"
    if p.startswith("upscalers/"):
        return "upscalers"

    # Sensible default for ComfyUI checkpoints
    return "diffusion_models"


def parse_hf_input(inp: str) -> Tuple[str, str]:
    """Return (repo_id, file_path).

    Supports:
    - https://huggingface.co/<org>/<repo>/(resolve|raw|blob|tree)/<rev>/<path>
    - <org>/<repo>:<path>
    """
    s = inp.strip()
    if not s:
        raise ValueError("Empty input")

    if s.startswith("http://") or s.startswith("https://"):
        s = s.split("?", 1)[0]
        m = re.search(r"huggingface\.co/([^/]+/[^/]+)/(resolve|raw|blob|tree)/[^/]+/(.+)$", s)
        if not m:
            raise ValueError("Invalid Hugging Face URL format")
        repo_id = m.group(1)
        file_path = m.group(3)
        return repo_id, file_path

    if ":" in s and re.match(r"^[^\s]+/[^\s]+:.+", s):
        repo_id, file_path = s.split(":", 1)
        return repo_id, file_path

    raise ValueError("Unsupported input. Use a Hugging Face URL or org/repo:path.")


def flatten_split_files(models_root: str) -> None:
    # Move files from any .../split_files/... up one level and delete split_files dirs.
    for root, dirs, _files in os.walk(models_root):
        if "split_files" in dirs:
            split_dir = os.path.join(root, "split_files")
            parent = root

            # Move all files inside split_dir (recursively) to parent.
            for r, _d, fs in os.walk(split_dir):
                for f in fs:
                    src = os.path.join(r, f)
                    dst = os.path.join(parent, f)
                    if os.path.isfile(src):
                        # Don't overwrite existing files
                        if not os.path.exists(dst):
                            shutil.move(src, dst)

            shutil.rmtree(split_dir, ignore_errors=True)


def move_exact_file_to_root(target_dir: str, filename: str) -> str:
    # Ensure the downloaded file ends up at target_dir/filename.
    desired = os.path.join(target_dir, filename)
    if os.path.isfile(desired):
        return desired

    found = None
    for r, _d, fs in os.walk(target_dir):
        if filename in fs:
            found = os.path.join(r, filename)
            break

    if found and found != desired:
        os.makedirs(target_dir, exist_ok=True)
        shutil.move(found, desired)
    return desired


def _install_single(hf_url_or_repo_path: str, models_root: str) -> str:
    """Download one HF file. Returns a status string."""
    try:
        repo_id, file_path = parse_hf_input(hf_url_or_repo_path)
    except ValueError as e:
        return f"⚠️ Skipped (parse error): {hf_url_or_repo_path} — {e}"

    category = detect_category(file_path)
    target_dir = os.path.join(models_root, category)
    os.makedirs(target_dir, exist_ok=True)

    hf_hub_download(
        repo_id=repo_id,
        filename=file_path,
        repo_type="model",
        local_dir=target_dir,
        local_dir_use_symlinks=False,
    )

    fname = os.path.basename(file_path)

    flatten_split_files(target_dir)
    final_path = move_exact_file_to_root(target_dir, fname)

    # Clean empty dirs (best-effort).
    for r, d, f in os.walk(target_dir, topdown=False):
        if r == target_dir:
            continue
        try:
            if not d and not f:
                os.rmdir(r)
        except OSError:
            pass

    if not os.path.isfile(final_path):
        return f"⚠️ Downloaded but file not found: expected {final_path}"

    return f"✅ {fname} → {category}"


# ---------------------------------------------------------------------------
# Maximum number of file slots exposed in the node UI.
# Only non-empty entries are downloaded.
# ---------------------------------------------------------------------------
MAX_FILE_SLOTS = 10


class HFBatchModelInstaller:
    """ComfyUI node: download multiple HF files into the correct ComfyUI models folders."""

    @classmethod
    def INPUT_TYPES(cls):
        inputs = {
            "required": {
                "hf_url_1": ("STRING", {"multiline": False, "default": ""}),
            },
            "optional": {
                "models_root_override": ("STRING", {"multiline": False, "default": ""}),
            },
        }
        # Add slots 2-10 as optional inputs
        for i in range(2, MAX_FILE_SLOTS + 1):
            inputs["optional"][f"hf_url_{i}"] = ("STRING", {"multiline": False, "default": ""})
        return inputs

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status",)
    FUNCTION = "install_batch"
    CATEGORY = "utils"

    def install_batch(self, hf_url_1: str = "", models_root_override: str = "", **kwargs):
        models_root = models_root_override.strip() or _models_root_default()
        if not os.path.isdir(models_root):
            os.makedirs(models_root, exist_ok=True)

        # Collect all non-empty URLs from the slots
        urls: List[str] = []
        if hf_url_1.strip():
            urls.append(hf_url_1.strip())
        for i in range(2, MAX_FILE_SLOTS + 1):
            val = kwargs.get(f"hf_url_{i}", "").strip()
            if val:
                urls.append(val)

        if not urls:
            return ("⚠️ No HF URLs provided.",)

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

        header = f"Batch complete: {success_count} succeeded, {fail_count} failed ({len(urls)} total)"
        return (header + "\n" + "\n".join(results),)
