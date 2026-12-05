#!/usr/bin/env python3
"""Probe camera indices, take one photo from each working camera, and report
the index and the saved image path so you can see which index is which camera.

Usage:
    python find_cameras.py [--max-index 10] [--out-dir output/camera_photos] [--warmup 15]
"""
import argparse
import sys
from pathlib import Path

import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-index", type=int, default=10, help="probe indices 0..N-1")
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "output" / "camera_photos"), help="where to save photos")
    parser.add_argument("--warmup", type=int, default=15,
                        help="frames to discard so auto-exposure settles")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # AVFoundation is the reliable backend on macOS; fall back to default elsewhere.
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY

    found = []
    for index in range(args.max_index):
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue

        frame = None
        for _ in range(args.warmup):
            ok, f = cap.read()
            if ok:
                frame = f
        cap.release()

        if frame is None:
            print(f"index {index}: opened but returned no frames, skipping")
            continue

        path = out_dir / f"camera_{index}.jpg"
        cv2.imwrite(str(path), frame)
        h, w = frame.shape[:2]
        found.append((index, path))
        print(f"index {index}: {w}x{h} -> {path}")

    if not found:
        print("No cameras found. On macOS, check Terminal's camera permission in "
              "System Settings > Privacy & Security > Camera.")
        sys.exit(1)

    print(f"\nFound {len(found)} camera(s): indices {[i for i, _ in found]}")


if __name__ == "__main__":
    main()
