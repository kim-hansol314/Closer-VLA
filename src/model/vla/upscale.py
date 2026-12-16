"""
Upscaling of the magnify crop to the SigLIP input size.

The magnify window is usually much smaller than the image (e.g., ~67 px of a 224 frame for a 0.3 window), so it
has to be enlarged to 224 x 224 before SigLIP. Methods:
    bilinear / bicubic   -- interpolation (bilinear is the original Closer-VLA behaviour)
    <sr model name>      -- a pretrained super-resolution network (see SR_MODELS), loaded with spandrel

For a x`k` SR model, each crop is first resized to out_size / k (so a batch of crops of different sizes becomes
one tensor), then super-resolved to out_size. The SR network is frozen and never part of the VLA state dict.
Weights are expected in `weights_dir` under the file names below (same names as scripts/tests/sr_upscale_benchmark.py).
"""

import logging
import os
from typing import List

import torch
import torch.nn.functional as F

log = logging.getLogger(__name__)

INTERP_METHODS = ("bilinear", "bicubic")
SR_MODELS = {
    "esrgan_x2plus": "RealESRGAN_x2plus.pth",
    "esrgan_x4plus": "RealESRGAN_x4plus.pth",
    "general_x4v3": "realesr-general-x4v3.pth",
    "swinir_m_x2": "001_classicalSR_DF2K_s64w8_SwinIR-M_x2.pth",
    "swinir_m_x4": "001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth",
}
METHODS = INTERP_METHODS + tuple(SR_MODELS)


class CropUpscaler:
    def __init__(
        self,
        method: str = "bilinear",
        weights_dir: str = "checkpoints/sr",
        device: str = "cpu",
        half: bool = True,
    ):
        assert method in METHODS, f"Unknown upscale method {method}, choose from {METHODS}"
        self.method = method
        self.device = torch.device(device)
        self.model = None
        self.scale = 1
        if method in SR_MODELS:
            from spandrel import ImageModelDescriptor, ModelLoader

            path = os.path.join(weights_dir, SR_MODELS[method])
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"SR weights for {method} not found at {path}; see scripts/data/download_sr_weights.sh"
                )
            model = ModelLoader().load_from_file(path)
            assert isinstance(model, ImageModelDescriptor)
            model.to(self.device).eval()
            for p in model.model.parameters():
                p.requires_grad_(False)
            self.dtype = torch.float16 if half and model.supports_half and self.device.type == "cuda" else torch.float32
            if self.dtype == torch.float16:
                model.half()
            self.model = model
            self.scale = model.scale
            log.info(f"Magnify crop upscaling: {method} (x{self.scale}, {self.dtype}) from {path}")
        else:
            log.info(f"Magnify crop upscaling: {method} interpolation")

    @torch.no_grad()
    def __call__(self, crops: List[torch.Tensor], out_size: int) -> torch.Tensor:
        """crops: list of [1, 3, s_i, s_i] float tensors in [0, 255] -> [B, 3, out_size, out_size] float in [0, 255]"""
        if self.model is None:
            return torch.cat(
                [
                    F.interpolate(
                        c, size=(out_size, out_size), mode=self.method, align_corners=False, antialias=True
                    )
                    for c in crops
                ]
            )
        # bring every crop to the SR input size, then one batched SR pass
        lr_size = max(out_size // self.scale, 1)
        lr = torch.cat(
            [
                F.interpolate(c, size=(lr_size, lr_size), mode="bicubic", align_corners=False, antialias=True)
                for c in crops
            ]
        )
        x = (lr.to(self.device) / 255.0).clamp(0, 1).to(self.dtype)
        y = self.model(x).float().clamp(0, 1)  # the descriptor pads to the model's size requirements
        if y.shape[-1] != out_size:
            y = F.interpolate(y, size=(out_size, out_size), mode="bicubic", align_corners=False, antialias=True)
        return (y * 255.0).to(crops[0].device)
