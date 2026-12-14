"""Metric depth for the whole photo with Depth Anything V2 (Metric Indoor, Small).

Always run it on the full, unmodified image: the model judges distance from scene
context (plate, table, perspective). Masks are applied afterwards.
"""

from __future__ import annotations

import numpy as np


class DepthEstimator:
    def __init__(self, model_id: str, device: str | None = None):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(self.device).eval()

    def __call__(self, image_rgb: np.ndarray) -> np.ndarray:
        """Return depth in centimetres, shape (H, W) of the input image."""
        h, w = image_rgb.shape[:2]
        inputs = self.processor(images=image_rgb, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
        post = self.processor.post_process_depth_estimation(outputs, target_sizes=[(h, w)])
        depth_m = post[0]["predicted_depth"].float().cpu().numpy()
        return depth_m * 100.0
