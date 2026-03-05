# ComfyUI Model Installer (Hugging Face)

A small ComfyUI custom node that downloads a single model file from a Hugging Face URL (or `org/repo:path` shorthand),
drops it into the correct `ComfyUI/models/<category>/` folder, and flattens any `split_files/` nesting.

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
In ComfyUI: **utils → HF Model Installer**

Example input:
```
https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors
```

Or shorthand:
```
Comfy-Org/Wan_2.2_ComfyUI_Repackaged:split_files/vae/wan_2.1_vae.safetensors
```

## Notes
- Default models root is auto-detected from ComfyUI's folder structure when possible.
- You can override with environment variable:
  - `COMFYUI_MODELS_DIR=/path/to/ComfyUI/models`

## License
MIT
