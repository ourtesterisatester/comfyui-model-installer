# ComfyUI Model Installer (Hugging Face)

A set of ComfyUI custom nodes that download model files from Hugging Face,
drop them into the correct `ComfyUI/models/<category>/` folder, and flatten any `split_files/` nesting.

## Nodes

| Node | Description |
|---|---|
| **HF Model Installer** | Download a single model file |
| **HF Batch Model Installer** | Download up to 10 model files at once |
| **HF Text Model Installer** | Paste markdown/text — auto-extracts & downloads all HF links |

## Features
- Accepts Hugging Face links in `resolve/raw/blob` formats
- Also accepts shorthand: `org/repo:path/to/file.safetensors`
- Auto-detects target folder based on path (`diffusion_models`, `loras`, `text_encoders`, `vae`, `audio_encoders`, `controlnet`, `clip_vision`, `embeddings`, `upscalers`)
- Flattens `split_files/` directories so files end up where ComfyUI expects
- Returns a status string in the workflow output

## Install
```bash
cd /workspace/ComfyUI/custom_nodes
git clone https://github.com/<you>/comfyui-model-installer.git
cd comfyui-model-installer
pip install -r requirements.txt
```

Restart ComfyUI.

## Usage

### Single file — **utils → HF Model Installer**

Example input:
```
https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors
```

Or shorthand:
```
Comfy-Org/Wan_2.2_ComfyUI_Repackaged:split_files/vae/wan_2.1_vae.safetensors
```

### Multiple files — **utils → HF Batch Model Installer**

Paste up to 10 HF URLs (or shorthands) into the `hf_url_1` … `hf_url_10` fields.
Only non-empty slots are downloaded. The node returns a combined status report.

### From text / markdown — **utils → HF Text Model Installer**

Paste any markdown or text that contains Hugging Face links into the `text` field.
The node automatically extracts all HF URLs, downloads every model,
and returns a combined status report. Perfect for copying model lists
straight from workflow READMEs or documentation pages.

## Notes
- Default models root is auto-detected from ComfyUI's folder structure when possible.
- You can override with environment variable:
  - `COMFYUI_MODELS_DIR=/path/to/ComfyUI/models`

## License
MIT
