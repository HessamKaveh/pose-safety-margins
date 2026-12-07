"""Command line: `posemargins demo | calibrate | list`."""
import argparse
import os
import sys

import cv2
import numpy as np


def demo(a):
    from .core import SafetyMargins
    sm = SafetyMargins(a.model, alpha=a.alpha, mode=a.mode, calibration=a.calibration, device=a.device)
    src = int(a.source) if a.source.isdigit() else a.source
    if isinstance(src, str) and os.path.splitext(src)[1].lower() in (".jpg", ".jpeg", ".png", ".bmp"):
        img = cv2.imread(src)
        out = sm.draw(img, sm(img))
        cv2.imwrite(a.out or "posemargins_out.jpg", out)
        print("wrote", a.out or "posemargins_out.jpg")
        return
    cap = cv2.VideoCapture(src)
    writer = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        vis = sm.draw(frame, sm(frame))
        if a.out:
            if writer is None:
                fps = cap.get(cv2.CAP_PROP_FPS) or 25
                writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, vis.shape[1::-1])
            writer.write(vis)
        if a.show:
            cv2.imshow("posemargins", vis)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
    cap.release()
    if writer is not None:
        writer.release()
        print("wrote", a.out)


def calibrate(a):
    from .calibration import Calibration
    from .core import SafetyMargins
    from .data import collect, load_coco
    sm = SafetyMargins.__new__(SafetyMargins)
    from ultralytics import YOLO
    sm.model, sm.det_conf, sm.imgsz, sm.device = YOLO(a.model), a.det_conf, 640, a.device
    d = collect(sm.predict_raw, load_coco(a.annotations, a.images))
    cal = Calibration.fit(d["err"], d["h"], d["joint"], d["conf"], d["person"], alpha=a.alpha, mode=a.mode,
                          meta=dict(model=os.path.basename(a.model), data=os.path.basename(a.annotations)))
    cal.save(a.out)
    print(f"{len(np.unique(d['person']))} people, {len(d['err'])} joints, detection recall "
          f"{d['gt_detected'].mean():.1%} -> {a.out}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="posemargins", description="Conformal safety margins for human keypoints")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("demo", "calibrate"):
        p = sub.add_parser(name)
        p.add_argument("--model", default="yolo11s-pose.pt")
        p.add_argument("--alpha", type=float, default=0.1, help="miss rate: 0.1 = 90 %% guarantee")
        p.add_argument("--mode", default="whole-body", choices=["whole-body", "per-joint"])
        p.add_argument("--device", default=None)
        if name == "demo":
            p.add_argument("--source", required=True, help="image, video file or webcam index")
            p.add_argument("--out", default=None)
            p.add_argument("--show", action="store_true")
            p.add_argument("--calibration", default=None, help="your own calibration .json")
        else:
            p.add_argument("--images", required=True, help="image folder")
            p.add_argument("--annotations", required=True, help="COCO-format person keypoint json")
            p.add_argument("--out", required=True)
            p.add_argument("--det-conf", type=float, default=0.25)
    sub.add_parser("list")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        from .core import available_calibrations
        print("\n".join(available_calibrations()))
    else:
        {"demo": demo, "calibrate": calibrate}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
