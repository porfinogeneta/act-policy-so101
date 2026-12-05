"""Darkest-pixel overlay of many frames per camera (a black pen on a white table shows up in every
frame it was in), used to see all marker start positions at once.

    comp = {}
    for img in frames:  add_frame(comp, "cam_left", img)
    save(comp, out_dir)       # overlay_cam_left.jpg, overlay_cam_right.jpg, overlay_both.jpg
"""
from pathlib import Path

import cv2
import numpy as np


def add_frame(comp, cam, img):
    """Fold one BGR frame into the per-camera composite dict (pixelwise minimum)."""
    comp[cam] = img.copy() if cam not in comp else np.minimum(comp[cam], img)
    comp.setdefault("_count", {}).setdefault(cam, 0)
    comp["_count"][cam] += 1


def save(comp, out_dir):
    """Write overlay_<cam>.jpg per camera and overlay_both.jpg (left | right) into out_dir. Returns the paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = comp.get("_count", {})
    cams = [c for c in comp if c != "_count"]
    paths, shown = [], {}
    for cam in cams:
        im = comp[cam].copy()
        cv2.putText(im, f"{cam}: {counts.get(cam, '?')} first frames overlaid", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        path = out_dir / f"overlay_{cam}.jpg"
        cv2.imwrite(str(path), im)
        paths.append(path)
        shown[cam] = im
    if "cam_left" in shown and "cam_right" in shown:
        path = out_dir / "overlay_both.jpg"
        cv2.imwrite(str(path), np.hstack([shown["cam_left"], shown["cam_right"]]))
        paths.append(path)
    return paths
