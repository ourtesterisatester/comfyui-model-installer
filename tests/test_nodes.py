"""Unit tests for the comfyui-model-installer custom nodes.

Tests cover parsing, category detection, URL extraction, and node class structure.
Network-dependent download logic is mocked out.
"""

import os
import pytest
from unittest.mock import patch

# We need to test individual functions without ComfyUI runtime.
# Import the modules directly.
from model_installer import (
    parse_hf_input,
    detect_category,
    flatten_split_files,
    move_exact_file_to_root,
    HFModelInstaller,
)
from batch_model_installer import (
    _install_single,
    HFBatchModelInstaller,
    MAX_FILE_SLOTS,
)
from text_model_installer import (
    extract_hf_urls,
    HFTextModelInstaller,
)


# ── parse_hf_input ──────────────────────────────────────────────────

class TestParseHfInput:
    def test_full_url_resolve(self):
        url = "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors"
        repo, path = parse_hf_input(url)
        assert repo == "Comfy-Org/Wan_2.2_ComfyUI_Repackaged"
        assert path == "split_files/vae/wan_2.1_vae.safetensors"

    def test_full_url_blob(self):
        url = "https://huggingface.co/org/repo/blob/main/model.safetensors"
        repo, path = parse_hf_input(url)
        assert repo == "org/repo"
        assert path == "model.safetensors"

    def test_full_url_with_query_params(self):
        url = "https://huggingface.co/org/repo/resolve/main/model.safetensors?download=true"
        repo, path = parse_hf_input(url)
        assert repo == "org/repo"
        assert path == "model.safetensors"

    def test_shorthand(self):
        repo, path = parse_hf_input("Comfy-Org/Wan_2.2:split_files/vae/file.safetensors")
        assert repo == "Comfy-Org/Wan_2.2"
        assert path == "split_files/vae/file.safetensors"

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="Empty"):
            parse_hf_input("")

    def test_invalid_url_raises(self):
        with pytest.raises(ValueError):
            parse_hf_input("https://github.com/some/repo")

    def test_no_colon_raises(self):
        with pytest.raises(ValueError):
            parse_hf_input("just-some-text")


# ── detect_category ─────────────────────────────────────────────────

class TestDetectCategory:
    @pytest.mark.parametrize("path,expected", [
        ("diffusion_models/model.safetensors", "diffusion_models"),
        ("checkpoints/model.safetensors", "diffusion_models"),
        ("loras/my_lora.safetensors", "loras"),
        ("text_encoders/encoder.safetensors", "text_encoders"),
        ("vae/vae_model.safetensors", "vae"),
        ("audio_encoders/audio.safetensors", "audio_encoders"),
        ("controlnet/cn.safetensors", "controlnet"),
        ("clip_vision/clip.safetensors", "clip_vision"),
        ("clip_vision_models/clip.safetensors", "clip_vision"),
        ("embeddings/embed.safetensors", "embeddings"),
        ("upscalers/upscale.safetensors", "upscalers"),
        ("unknown/some_file.safetensors", "diffusion_models"),  # default
    ])
    def test_categories(self, path, expected):
        assert detect_category(path) == expected

    def test_strips_split_files_prefix(self):
        assert detect_category("split_files/vae/model.safetensors") == "vae"

    def test_strips_leading_dot_slash(self):
        assert detect_category("./loras/my_lora.safetensors") == "loras"


# ── extract_hf_urls ─────────────────────────────────────────────────

class TestExtractHfUrls:
    def test_extracts_from_markdown(self):
        text = """## Model links
**text_encoders**
- [qwen_2.5_vl_7b_fp8_scaled.safetensors](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors)

**loras**
- [Qwen-Edit.safetensors](https://huggingface.co/Comfy-Org/Qwen-Image-Edit_ComfyUI/resolve/main/split_files/loras/Qwen-Edit.safetensors)
- [Lightning.safetensors](https://huggingface.co/lightx2v/Qwen-Image-Lightning/resolve/main/Qwen-Image-Edit-2509/Lightning.safetensors)
"""
        urls = extract_hf_urls(text)
        assert len(urls) == 3
        assert "Qwen-Image_ComfyUI" in urls[0]
        assert "Qwen-Image-Edit_ComfyUI" in urls[1]
        assert "lightx2v" in urls[2]

    def test_deduplicates(self):
        text = """
[file](https://huggingface.co/org/repo/resolve/main/model.safetensors)
[file](https://huggingface.co/org/repo/resolve/main/model.safetensors)
"""
        urls = extract_hf_urls(text)
        assert len(urls) == 1

    def test_no_urls(self):
        assert extract_hf_urls("No HF links here.") == []

    def test_strips_trailing_punctuation(self):
        text = "Download from https://huggingface.co/org/repo/resolve/main/model.safetensors."
        urls = extract_hf_urls(text)
        assert len(urls) == 1
        assert not urls[0].endswith(".")

    def test_plain_urls_without_markdown(self):
        text = """
https://huggingface.co/Comfy-Org/Repo/resolve/main/vae/model.safetensors
https://huggingface.co/Comfy-Org/Repo/resolve/main/loras/lora.safetensors
"""
        urls = extract_hf_urls(text)
        assert len(urls) == 2


# ── flatten_split_files ─────────────────────────────────────────────

class TestFlattenSplitFiles:
    def test_flattens_split_dir(self, tmp_path):
        split_dir = tmp_path / "split_files"
        split_dir.mkdir()
        (split_dir / "file.safetensors").write_text("data")

        flatten_split_files(str(tmp_path))

        assert (tmp_path / "file.safetensors").exists()
        assert not split_dir.exists()

    def test_no_split_dir_is_noop(self, tmp_path):
        (tmp_path / "model.safetensors").write_text("data")
        flatten_split_files(str(tmp_path))
        assert (tmp_path / "model.safetensors").exists()


# ── move_exact_file_to_root ──────────────────────────────────────────

class TestMoveExactFileToRoot:
    def test_already_at_root(self, tmp_path):
        (tmp_path / "model.safetensors").write_text("data")
        result = move_exact_file_to_root(str(tmp_path), "model.safetensors")
        assert os.path.basename(result) == "model.safetensors"

    def test_nested_file_moved(self, tmp_path):
        nested = tmp_path / "sub" / "deep"
        nested.mkdir(parents=True)
        (nested / "model.safetensors").write_text("data")

        result = move_exact_file_to_root(str(tmp_path), "model.safetensors")
        assert os.path.isfile(result)
        assert os.path.dirname(result) == str(tmp_path)


# ── Node class structure ─────────────────────────────────────────────

class TestNodeStructure:
    """Verify all three nodes satisfy ComfyUI's expected interface."""

    @pytest.mark.parametrize("cls", [HFModelInstaller, HFBatchModelInstaller, HFTextModelInstaller])
    def test_has_required_attrs(self, cls):
        assert hasattr(cls, "INPUT_TYPES")
        assert hasattr(cls, "RETURN_TYPES")
        assert hasattr(cls, "RETURN_NAMES")
        assert hasattr(cls, "FUNCTION")
        assert hasattr(cls, "CATEGORY")

    @pytest.mark.parametrize("cls", [HFModelInstaller, HFBatchModelInstaller, HFTextModelInstaller])
    def test_input_types_is_dict(self, cls):
        it = cls.INPUT_TYPES()
        assert isinstance(it, dict)
        assert "required" in it

    def test_batch_has_all_slots(self):
        it = HFBatchModelInstaller.INPUT_TYPES()
        assert "hf_url_1" in it["required"]
        for i in range(2, MAX_FILE_SLOTS + 1):
            assert f"hf_url_{i}" in it["optional"]

    def test_text_has_multiline_field(self):
        it = HFTextModelInstaller.INPUT_TYPES()
        assert "text" in it["required"]
        assert it["required"]["text"][1]["multiline"] is True


# ── _install_single (mocked download) ───────────────────────────────

class TestInstallSingle:
    def test_successful_install(self, tmp_path):
        models_root = tmp_path / "models"
        models_root.mkdir()

        with patch("batch_model_installer.hf_hub_download") as mock_dl:
            # Simulate hf_hub_download placing the file in the target dir
            def side_effect(repo_id, filename, repo_type, local_dir, local_dir_use_symlinks):
                cat_dir = os.path.join(str(local_dir))
                os.makedirs(cat_dir, exist_ok=True)
                fpath = os.path.join(cat_dir, os.path.basename(filename))
                with open(fpath, "w") as f:
                    f.write("fake_model_data")
                return fpath

            mock_dl.side_effect = side_effect

            result = _install_single(
                "Comfy-Org/Repo:vae/model.safetensors",
                str(models_root),
            )
            assert result.startswith("✅")
            assert "model.safetensors" in result

    def test_parse_error_returns_warning(self, tmp_path):
        result = _install_single("invalid_input_no_colon", str(tmp_path))
        assert result.startswith("⚠️")


# ── HFBatchModelInstaller (mocked) ──────────────────────────────────

class TestBatchInstaller:
    def test_no_urls_warning(self):
        node = HFBatchModelInstaller()
        (status,) = node.install_batch(hf_url_1="")
        assert "No HF URLs" in status

    def test_invokes_install_single(self, tmp_path):
        models_root = str(tmp_path)
        node = HFBatchModelInstaller()

        with patch("batch_model_installer._install_single", return_value="✅ ok") as mock:
            (status,) = node.install_batch(
                hf_url_1="Comfy-Org/A:vae/a.safetensors",
                models_root_override=models_root,
                hf_url_2="Comfy-Org/B:loras/b.safetensors",
            )
            assert mock.call_count == 2
            assert "2 succeeded" in status


# ── HFTextModelInstaller (mocked) ───────────────────────────────────

class TestTextInstaller:
    def test_no_urls_warning(self):
        node = HFTextModelInstaller()
        (status,) = node.install_from_text(text="No links here.")
        assert "No Hugging Face URLs" in status

    def test_extracts_and_installs(self, tmp_path):
        markdown = """
- [model.safetensors](https://huggingface.co/org/repo/resolve/main/vae/model.safetensors)
- [lora.safetensors](https://huggingface.co/org/repo/resolve/main/loras/lora.safetensors)
"""
        node = HFTextModelInstaller()

        with patch("text_model_installer._install_single", return_value="✅ ok") as mock:
            (status,) = node.install_from_text(
                text=markdown,
                models_root_override=str(tmp_path),
            )
            assert mock.call_count == 2
            assert "2 succeeded" in status
