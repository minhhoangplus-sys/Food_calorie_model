"""Exact food outlines inside YOLO boxes with MobileSAM (zero-shot, box prompts).

MobileSAM doesn't know what food it is cutting out; YOLO provides the label and the box.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def expand_boxes(boxes: np.ndarray, ratio: float, w: int, h: int) -> np.ndarray:
    """Grow each [x1, y1, x2, y2] box by `ratio` of its size on every side, clipped to the image."""
    if len(boxes) == 0:
        return boxes
    b = boxes.astype(np.float64).copy()
    dw = (b[:, 2] - b[:, 0]) * ratio
    dh = (b[:, 3] - b[:, 1]) * ratio
    b[:, 0] = np.clip(b[:, 0] - dw, 0, w - 1)
    b[:, 1] = np.clip(b[:, 1] - dh, 0, h - 1)
    b[:, 2] = np.clip(b[:, 2] + dw, 0, w - 1)
    b[:, 3] = np.clip(b[:, 3] + dh, 0, h - 1)
    return b


def box_masks(boxes: Sequence[Sequence[float]], w: int, h: int) -> list[np.ndarray]:
    """Plain rectangular masks, used when SAM is off or fails."""
    out = []
    for x1, y1, x2, y2 in boxes:
        m = np.zeros((h, w), dtype=bool)
        m[int(y1) : int(np.ceil(y2)), int(x1) : int(np.ceil(x2))] = True
        out.append(m)
    return out


class Segmenter:
    def __init__(self, weights: str):
        from ultralytics import SAM

        self.model = SAM(weights)

    def __call__(self, image_bgr: np.ndarray, boxes: np.ndarray) -> list[np.ndarray]:
        """One boolean (H, W) mask per box, in the same order as `boxes`."""
        h, w = image_bgr.shape[:2]
        if len(boxes) == 0:
            return []
        res = self.model(image_bgr, bboxes=boxes.tolist(), verbose=False)[0]
        if res.masks is None:
            return box_masks(boxes, w, h)
        masks = res.masks.data.cpu().numpy().astype(bool)
        if masks.shape[1:] != (h, w):  # safety: resize to the original image size
            import cv2

            masks = np.stack(
                [cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0 for m in masks]
            )
        return list(masks)
