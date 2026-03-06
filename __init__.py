try:
    from .model_installer import HFModelInstaller
    from .batch_model_installer import HFBatchModelInstaller
    from .text_model_installer import HFTextModelInstaller
except ImportError:
    from model_installer import HFModelInstaller
    from batch_model_installer import HFBatchModelInstaller
    from text_model_installer import HFTextModelInstaller

NODE_CLASS_MAPPINGS = {
    "HFModelInstaller": HFModelInstaller,
    "HFBatchModelInstaller": HFBatchModelInstaller,
    "HFTextModelInstaller": HFTextModelInstaller,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "HFModelInstaller": "HF Model Installer",
    "HFBatchModelInstaller": "HF Batch Model Installer",
    "HFTextModelInstaller": "HF Text Model Installer",
}

