"""Demo GIF for the README: the same street scene, clean (left) and with camera motion blur (right).
The discs come from the shipped whole-body 90 % calibration; under blur they grow on their own.

    python src/make_demo.py /path/to/MOT17/train/MOT17-09-FRCNN/img1 results/figures/demo.gif
"""
import glob
import os
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from posemargins import SafetyMargins, corruptions  # noqa: E402


def label(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(img, text, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main(src, out, start=0, n=60, step=2, width=480):
    sm = SafetyMargins("yolo11s-pose.pt", alpha=0.1, mode="whole-body")
    files = sorted(glob.glob(os.path.join(src, "*.jpg")))[start:start + n * step:step]
    frames = []
    for f in files:
        img = cv2.imread(f)
        blur = corruptions.apply(img, "motion_blur", 3, seed=7)
        pa, pb = sm(img), sm(blur)
        s = width / img.shape[1]
        small = lambda x: cv2.resize(x, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)  # noqa: E731
        a = label(small(sm.draw(img, pa, thickness=3)), f"clean camera: {len(pa)} people")
        b = label(small(sm.draw(blur, pb, thickness=3)), f"motion blur: {len(pb)} people, larger discs")
        both = np.hstack([a, b])
        frames.append(Image.fromarray(cv2.cvtColor(both, cv2.COLOR_BGR2RGB)).quantize(colors=128))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=120, loop=0, optimize=True)
    print(out, f"{os.path.getsize(out) / 1e6:.1f} MB, {len(frames)} frames")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(int(x) for x in sys.argv[3:]))
