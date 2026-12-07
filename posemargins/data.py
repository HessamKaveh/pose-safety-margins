"""Run a pose model on a COCO-format keypoint dataset and collect per-joint errors for calibration.

Detections are matched to ground-truth people by box IoU (Hungarian, IoU >= 0.5), *not* by keypoint
similarity, so that badly posed but well detected people are kept. Ground-truth people without a match
are counted as missed detections: no margin can protect a person the detector does not see.
"""
import os

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def box_iou(a, b):
    """a: (N, 4), b: (M, 4) in x1y1x2y2 -> (N, M)."""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], axis=1)  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match(gt_boxes, det_boxes, thr=0.5):
    """Pairs (gt_index, det_index) with IoU >= thr, maximising total IoU."""
    if len(gt_boxes) == 0 or len(det_boxes) == 0:
        return []
    iou = box_iou(gt_boxes, det_boxes)
    r, c = linear_sum_assignment(-iou)
    return [(i, j) for i, j in zip(r, c) if iou[i, j] >= thr]


def load_coco(ann_file, img_dir):
    """List of (image path, gt boxes x1y1x2y2 (P, 4), gt keypoints (P, 17, 3), meta) for images with people."""
    from pycocotools.coco import COCO
    coco = COCO(ann_file)
    items = []
    for img_id in sorted(coco.getImgIds(catIds=[1])):
        info = coco.imgs[img_id]
        anns = [a for a in coco.loadAnns(coco.getAnnIds(imgIds=img_id, iscrowd=False)) if a["num_keypoints"] > 0]
        if not anns:
            continue
        boxes = np.float32([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                            for a in anns])
        kpts = np.float32([np.reshape(a["keypoints"], (17, 3)) for a in anns])
        items.append((os.path.join(img_dir, info["file_name"]), boxes, kpts,
                      dict(img_id=img_id, area=np.float32([a["area"] for a in anns]))))
    return items


def collect(predict_raw, items, transform=None, progress=True):
    """Run `predict_raw(image) -> boxes, scores, kpts, kconf` over `items` and return a dict of flat arrays
    over labelled joints of *detected* people, plus per-person detection bookkeeping."""
    rows, people = [], []
    pid = 0
    it = items
    if progress:
        try:
            from tqdm import tqdm
            it = tqdm(items, desc="images", leave=False)
        except ImportError:
            pass
    for path, gb, gk, meta in it:
        img = cv2.imread(path)
        if transform is not None:
            img = transform(img, meta["img_id"])
        boxes, scores, kpts, kconf = predict_raw(img)
        pairs = dict(match(gb, boxes))
        for i in range(len(gb)):
            vis = gk[i, :, 2]
            people.append((meta["img_id"], i in pairs, int((vis > 0).sum()), float(gb[i, 3] - gb[i, 1]),
                           float(meta["area"][i]), len(gb)))
            if i not in pairs:
                continue
            d = pairs[i]
            h = float(boxes[d, 3] - boxes[d, 1])          # detected box: what is available at run time
            for j in np.nonzero(vis > 0)[0]:
                e = float(np.linalg.norm(kpts[d, j] - gk[i, j, :2]))
                rows.append((pid, j, e, h, float(kconf[d, j]), int(vis[j]), meta["img_id"], len(gb),
                             float(meta["area"][i])))
            pid += 1
    r = np.array(rows, np.float64).reshape(-1, 9)
    p = np.array(people, np.float64).reshape(-1, 6)
    return dict(person=r[:, 0].astype(np.int64), joint=r[:, 1].astype(np.int64), err=r[:, 2], h=r[:, 3],
                conf=r[:, 4], v=r[:, 5].astype(np.int64), img=r[:, 6].astype(np.int64),
                n_people=r[:, 7].astype(np.int64), area=r[:, 8],
                gt_img=p[:, 0].astype(np.int64), gt_detected=p[:, 1].astype(bool), gt_n_kpts=p[:, 2],
                gt_h=p[:, 3], gt_area=p[:, 4], gt_n_people=p[:, 5])


def save(d, path):
    np.savez_compressed(path, **d)


def load(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}
