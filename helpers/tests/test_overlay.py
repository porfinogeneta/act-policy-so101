import cv2
import numpy as np

import overlay


def test_overlay_keeps_the_darkest_pixel_and_writes_three_images(tmp_path):
    white = np.full((48, 64, 3), 255, np.uint8)
    pen_a, pen_b = white.copy(), white.copy()
    pen_a[10, 10] = 0
    pen_b[30, 40] = 0
    comp = {}
    for cam in ("cam_left", "cam_right"):
        overlay.add_frame(comp, cam, pen_a)
        overlay.add_frame(comp, cam, pen_b)
    paths = overlay.save(comp, tmp_path)
    assert sorted(p.name for p in paths) == ["overlay_both.jpg", "overlay_cam_left.jpg", "overlay_cam_right.jpg"]
    left = cv2.imread(str(tmp_path / "overlay_cam_left.jpg"))
    assert left[10, 10].max() < 80 and left[30, 40].max() < 80          # both pens survived (jpeg tolerance)
    assert cv2.imread(str(tmp_path / "overlay_both.jpg")).shape[1] == 2 * 64


def test_save_without_both_cameras_writes_no_combined_image(tmp_path):
    comp = {}
    overlay.add_frame(comp, "cam_left", np.full((10, 10, 3), 255, np.uint8))
    assert [p.name for p in overlay.save(comp, tmp_path)] == ["overlay_cam_left.jpg"]
