"""Parametric luminosity masks using LuminocityMaskCreate's channel processing."""
import numpy as np
import torch
from PIL import Image, ImageFilter

from .lum_masks_node import apply_curve, info_image


class LumMaskParametric:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "mode": (["range", "bell"],),
            "lum_channel": (["ALL", "R", "G", "B", "Magenta", "Cyan", "Yellow", "Skin_tone"],),
            "range_min": ("FLOAT", {"default": 64, "min": 0, "max": 255, "step": 1}),
            "range_max": ("FLOAT", {"default": 192, "min": 0, "max": 255, "step": 1}),
            "edge_softness": ("FLOAT", {"default": 32, "min": 0, "max": 255, "step": 1,
                                        "tooltip": "Width of each transition outside the selected range, in brightness levels."}),
            "center": ("FLOAT", {"default": 128, "min": 0, "max": 255, "step": 1}),
            "width": ("FLOAT", {"default": 64, "min": 1, "max": 255, "step": 1,
                                "tooltip": "Bell curve standard deviation in brightness levels."}),
            "lum_mask_gain": ("FLOAT", {"default": 1, "min": 0, "max": 1, "step": 0.01}),
            "invert": ("BOOLEAN", {"default": False}),
            "lum_mask_smooth": ("INT", {"default": 0, "min": 0, "max": 100,
                                         "tooltip": "Spatial Gaussian blur radius in pixels."}),
            "make_info_image": (["yes", "no"],),
        }}

    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE")
    RETURN_NAMES = ("IMAGE", "LUM_MASK", "INFO_IMAGE")
    FUNCTION = "create_mask"
    CATEGORY = "MaelstromTools"
    DESCRIPTION = ("Range selects brightness between min and max with soft transitions outside the range. "
                   "Bell selects around center with Gaussian width. Gain, inversion, and spatial blur apply after the curve.")

    @staticmethod
    def make_curve(mode, range_min, range_max, edge_softness, center, width, gain, invert):
        x = np.arange(256, dtype=np.float32)
        if mode == "range":
            if range_min > range_max:
                raise ValueError("range_min must be less than or equal to range_max")
            if edge_softness <= 0:
                curve = ((x >= range_min) & (x <= range_max)).astype(np.float32)
            else:
                left = np.clip((x - (range_min - edge_softness)) / edge_softness, 0, 1)
                right = np.clip(((range_max + edge_softness) - x) / edge_softness, 0, 1)
                curve = (left * left * (3 - 2 * left)) * (right * right * (3 - 2 * right))
        elif mode == "bell":
            if width <= 0:
                raise ValueError("width must be positive")
            curve = np.exp(-0.5 * ((x - center) / width) ** 2)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        if invert:
            curve = 1 - curve
        return np.clip(curve * gain, 0, 1)

    def create_mask(self, image, mode="range", lum_channel="ALL", range_min=64, range_max=192,
                    edge_softness=32, center=128, width=64, lum_mask_gain=1, invert=False,
                    lum_mask_smooth=0, make_info_image="yes"):
        curve = self.make_curve(mode, range_min, range_max, edge_softness, center, width, lum_mask_gain, invert)
        x = np.arange(256)
        masks, previews = [], []
        for frame in image:
            pixels = frame.detach().cpu().numpy()
            mask = apply_curve(x, curve * 255, pixels, lum_channel)
            if lum_mask_smooth:
                mask = mask.filter(ImageFilter.GaussianBlur(lum_mask_smooth))
            masks.append(torch.from_numpy(np.array(mask, dtype=np.float32) / 255))
            preview = info_image(x, curve * 255, pixels, make_info_image, lum_channel)
            previews.append(torch.from_numpy(np.array(preview.convert("RGB"), dtype=np.float32) / 255))
        return (image, torch.stack(masks), torch.stack(previews))


NODE_CLASS_MAPPINGS = {"LumMaskParametric": LumMaskParametric}
NODE_DISPLAY_NAME_MAPPINGS = {"LumMaskParametric": "Luminocity Mask Create Parametric"}
