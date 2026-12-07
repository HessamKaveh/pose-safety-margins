"""Part 2: the package on an off-the-shelf detector (YOLO11-pose), end to end, no ground-truth boxes.

    python src/yolo_study.py collect     # run YOLO11{n,s,m}-pose on COCO val2017 (+ corruptions for s) -> cache/yolo_*.npz
    python src/yolo_study.py analyze     # repeated splits -> results/yolo.json, figures, shipped calibrations

Every number comes from 50/50 calibration/test splits of COCO val2017 *images*, repeated R times.
"""
import json
import os
import sys
import zlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from posemargins import Calibration, corruptions, cp_quantile  # noqa: E402
from posemargins.calibration import JOINTS  # noqa: E402
from posemargins.core import CAL_DIR, _cal_name  # noqa: E402
from posemargins.data import collect, load, load_coco, save  # noqa: E402

COCO_ROOT = os.environ.get("COCO_ROOT", os.path.expanduser("~/datasets/coco"))
CACHE, RES, FIG = (os.path.join(ROOT, p) for p in ("cache", "results", "results/figures"))
MODELS = ["yolo11n-pose", "yolo11s-pose", "yolo11m-pose"]
SHIFT_MODEL = "yolo11s-pose"
SHIFTS = ["motion_blur", "low_light", "jpeg"]
ALPHAS = [0.2, 0.1, 0.05]
MODES = ["per-joint", "whole-body"]
R = int(os.environ.get("REPEATS", 100))
BODY_CM = 170.0


def cache_path(model, cond):
    return os.path.join(CACHE, f"yolo_{model}_{cond}.npz")


def run_collect():
    from ultralytics import YOLO
    os.makedirs(CACHE, exist_ok=True)
    items = load_coco(os.path.join(COCO_ROOT, "annotations", "person_keypoints_val2017.json"),
                      os.path.join(COCO_ROOT, "val2017"))
    jobs = [(m, "clean") for m in MODELS] + [(SHIFT_MODEL, f"{c}_s3") for c in SHIFTS]
    for model, cond in jobs:
        out = cache_path(model, cond)
        if os.path.exists(out):
            continue
        yolo = YOLO(model + ".pt")

        def predict_raw(img):
            r = yolo.predict(img, conf=0.25, imgsz=640, verbose=False)[0]
            if r.keypoints is None or len(r.boxes) == 0:
                return np.zeros((0, 4)), np.zeros(0), np.zeros((0, 17, 2)), np.zeros((0, 17))
            return (r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.keypoints.xy.cpu().numpy(),
                    r.keypoints.conf.cpu().numpy())

        transform = None
        if cond != "clean":
            name = cond[:-3]
            transform = lambda img, img_id, name=name: corruptions.apply(  # noqa: E731
                img, name, 3, zlib.crc32(f"{img_id}-{name}-3".encode()))
        d = collect(predict_raw, items, transform=transform)
        save(d, out)
        print(f"{model} {cond}: {len(np.unique(d['person']))} people, recall {d['gt_detected'].mean():.3f}", flush=True)


def sub(d, k):
    n = len(d["err"])
    return {key: v[k] for key, v in d.items() if isinstance(v, np.ndarray) and len(v) == n}


def coverage(cal, t):
    inside = t["err"] <= cal.radius_flat(t["h"], t["joint"], t["conf"])
    _, inv = np.unique(t["person"], return_inverse=True)
    allin = np.ones(inv.max() + 1, bool); np.logical_and.at(allin, inv, inside)
    return inside, allin


def fit(c, alpha, mode, seed=0):
    return Calibration.fit(c["err"], c["h"], c["joint"], c["conf"], c["person"], alpha=alpha, mode=mode, seed=seed)


def splits(d, frac=0.5):
    imgs = np.unique(d["img"])
    for r in range(R):
        sel = np.random.default_rng(r).permutation(imgs)[: int(len(imgs) * frac)]
        yield np.isin(d["img"], sel), r


def rng_ci(x):
    return [float(np.mean(x)), float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def fixed_baseline(c, t, alpha):
    """Conformal with one radius per joint (e / h), no use of the model's confidence (method B of part 1)."""
    q = np.array([cp_quantile(c["err"][c["joint"] == j] / c["h"][c["joint"] == j], alpha) for j in range(17)])
    return t["err"] <= q[t["joint"]] * t["h"], q[t["joint"]] * t["h"]


def analyze():
    os.makedirs(FIG, exist_ok=True)
    res = {"repeats": R}
    clean = {m: load(cache_path(m, "clean")) for m in MODELS}

    # 1. detection: who never gets a disc
    res["detection"] = {}
    for m, d in clean.items():
        det = d["gt_detected"]
        nk, h = d["gt_n_kpts"], d["gt_h"]
        res["detection"][m] = dict(recall=float(det.mean()),
                                   recall_ge10_kpts=float(det[nk >= 10].mean()),
                                   recall_lt5_kpts=float(det[nk < 5].mean()),
                                   recall_small=float(det[h < 64].mean()), recall_large=float(det[h >= 128].mean()),
                                   recall_crowd5=float(det[d["gt_n_people"] >= 5].mean()),
                                   n_gt=int(len(det)), n_detected=int(det.sum()))

    # 2. coverage and size, per model, alpha, mode (+ fixed-radius baseline)
    res["clean"] = {}
    for m, d in clean.items():
        res["clean"][m] = {}
        for alpha in ALPHAS:
            out = {}
            for mode in MODES:
                jc, pc, med, wr = [], [], [], []
                for c, r in splits(d):
                    cal = fit(sub(d, c), alpha, mode, seed=r)
                    t = sub(d, ~c)
                    inside, allin = coverage(cal, t)
                    rad = cal.radius_flat(t["h"], t["joint"], t["conf"])
                    jc.append(inside.mean()); pc.append(allin.mean())
                    med.append(np.median(rad / t["h"]) * BODY_CM)
                    w = np.isin(t["joint"], [9, 10]); wr.append(np.median(rad[w] / t["h"][w]) * BODY_CM)
                out[mode] = dict(joint_cov=rng_ci(jc), person_cov=rng_ci(pc), median_cm=rng_ci(med),
                                 wrist_median_cm=rng_ci(wr))
            jc, pc, med = [], [], []
            for c, r in splits(d):
                t = sub(d, ~c)
                inside, rad = fixed_baseline(sub(d, c), t, alpha)
                _, inv = np.unique(t["person"], return_inverse=True)
                allin = np.ones(inv.max() + 1, bool); np.logical_and.at(allin, inv, inside)
                jc.append(inside.mean()); pc.append(allin.mean()); med.append(np.median(rad / t["h"]) * BODY_CM)
            out["fixed"] = dict(joint_cov=rng_ci(jc), person_cov=rng_ci(pc), median_cm=rng_ci(med))
            res["clean"][m][str(alpha)] = out

    # 3. subgroups (s model, alpha 0.1): occluded joints, crowds, small people
    d = clean[SHIFT_MODEL]
    groups = {"visible joints": lambda t: t["v"] == 2, "occluded joints": lambda t: t["v"] == 1,
              "alone in image": lambda t: t["n_people"] == 1, "5+ people": lambda t: t["n_people"] >= 5,
              "small (box < 128 px)": lambda t: t["h"] < 128, "large (box >= 256 px)": lambda t: t["h"] >= 256,
              "wrists": lambda t: np.isin(t["joint"], [9, 10])}
    res["subgroups"] = {}
    for mode in MODES + ["fixed"]:
        acc = {g: [] for g in groups}
        for c, r in splits(d):
            t = sub(d, ~c)
            if mode == "fixed":
                inside, _ = fixed_baseline(sub(d, c), t, 0.1)
            else:
                inside, _ = coverage(fit(sub(d, c), 0.1, mode, seed=r), t)
            for g, f in groups.items():
                acc[g].append(inside[f(t)].mean())
        res["subgroups"][mode] = {g: rng_ci(v) for g, v in acc.items()}

    # 4. shift: calibrate clean, deploy corrupted; then recalibrate with a few corrupted images
    res["shift"] = {}
    for sh in SHIFTS:
        ds = load(cache_path(SHIFT_MODEL, f"{sh}_s3"))
        entry = {"recall": float(ds["gt_detected"].mean())}
        for mode in MODES:
            stale, fresh = {"j": [], "p": []}, {}
            for c, r in splits(d):
                cal = fit(sub(d, c), 0.1, mode, seed=r)
                test_imgs = np.unique(d["img"][~c])
                t = sub(ds, np.isin(ds["img"], test_imgs))
                inside, allin = coverage(cal, t)
                stale["j"].append(inside.mean()); stale["p"].append(allin.mean())
            entry[mode] = {"clean_calibration": dict(joint_cov=rng_ci(stale["j"]), person_cov=rng_ci(stale["p"]))}
            for n_img in (50, 200, 1000):
                j, p = [], []
                for c, r in splits(ds):
                    imgs = np.unique(ds["img"][c])
                    few = np.random.default_rng(1000 + r).permutation(imgs)[:n_img]
                    cal = fit(sub(ds, np.isin(ds["img"], few)), 0.1, mode, seed=r)
                    inside, allin = coverage(cal, sub(ds, ~c))
                    j.append(inside.mean()); p.append(allin.mean())
                fresh[n_img] = dict(joint_cov=rng_ci(j), person_cov=rng_ci(p))
            entry[mode]["recalibrated"] = fresh
        res["shift"][sh] = entry

    with open(os.path.join(RES, "yolo.json"), "w") as f:
        json.dump(res, f, indent=1)

    # shipped calibrations: fitted on all of COCO val2017
    os.makedirs(CAL_DIR, exist_ok=True)
    for m, d in clean.items():
        for alpha in ALPHAS:
            for mode in MODES:
                cal = Calibration.fit(d["err"], d["h"], d["joint"], d["conf"], d["person"], alpha=alpha, mode=mode,
                                      meta=dict(model=m + ".pt", data="COCO val2017 person keypoints",
                                                detection_recall=round(float(d["gt_detected"].mean()), 4)))
                cal.save(os.path.join(CAL_DIR, _cal_name(m, mode, alpha) + ".json"))
    figures(res, clean)
    report(res)


def figures(res, clean):
    # coverage vs target for every model / mode
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    col = {"fixed": "#1f77b4", "per-joint": "#2ca02c", "whole-body": "#9467bd"}
    for k, (key, lab) in enumerate([("joint_cov", "joint coverage"), ("person_cov", "person coverage (all joints)")]):
        for mode in ["fixed", "per-joint", "whole-body"]:
            for mi, m in enumerate(MODELS):
                xs = [1 - a for a in ALPHAS]
                ys = [res["clean"][m][str(a)][mode][key][0] for a in ALPHAS]
                ax[k].plot(xs, ys, "o-", color=col[mode], alpha=0.4 + 0.3 * mi, label=mode if mi == 1 else None)
        ax[k].plot([0.75, 1], [0.75, 1], "k--", lw=1)
        ax[k].set_xlabel("target 1 - alpha"); ax[k].set_ylabel(lab); ax[k].set_title(lab)
        ax[k].set_ylim(0.3, 1.0); ax[k].legend()
    fig.suptitle("YOLO11 n / s / m pose on COCO val2017 (detected people)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "yolo_coverage.png"), dpi=130); plt.close(fig)

    # shift + recalibration
    fig, ax = plt.subplots(1, len(SHIFTS), figsize=(12, 3.6), sharey=True)
    for k, sh in enumerate(SHIFTS):
        e = res["shift"][sh]["whole-body"]
        xs = ["clean cal.", "50 img", "200 img", "1000 img"]
        ys = [e["clean_calibration"]["person_cov"][0]] + [e["recalibrated"][n]["person_cov"][0] for n in (50, 200, 1000)]
        lo = [e["clean_calibration"]["person_cov"][1]] + [e["recalibrated"][n]["person_cov"][1] for n in (50, 200, 1000)]
        hi = [e["clean_calibration"]["person_cov"][2]] + [e["recalibrated"][n]["person_cov"][2] for n in (50, 200, 1000)]
        ax[k].bar(xs, ys, color=["#d62728"] + ["#9467bd"] * 3,
                  yerr=[np.array(ys) - lo, np.array(hi) - ys], capsize=3)
        ax[k].axhline(0.9, color="k", ls="--", lw=1)
        ax[k].set_title(sh.replace("_", " ") + " (sev. 3)"); ax[k].set_ylim(0.5, 1)
    ax[0].set_ylabel("whole-body person coverage")
    fig.suptitle("Calibrated on clean images vs recalibrated with N corrupted images (target 90 %)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "yolo_recalibration.png"), dpi=130); plt.close(fig)

    # per-joint disc size (s model, whole-body, alpha 0.1, median over test people)
    d = clean[SHIFT_MODEL]
    cal = fit(d, 0.1, "whole-body")
    rad = cal.radius_flat(d["h"], d["joint"], d["conf"]) / d["h"] * BODY_CM
    med = [np.median(rad[d["joint"] == j]) for j in range(17)]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.bar(JOINTS, med, color="#9467bd"); ax.set_ylabel("median radius (cm, 170 cm person)")
    ax.set_title(f"{SHIFT_MODEL}, whole-body 90 % discs"); plt.xticks(rotation=60)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "yolo_joint_radius.png"), dpi=130); plt.close(fig)


def report(res):
    p = lambda x: f"{100 * x[0]:.1f} % [{100 * x[1]:.1f}, {100 * x[2]:.1f}]"  # noqa: E731
    print("\n== detection recall ==")
    for m, e in res["detection"].items():
        print(m, {k: round(v, 3) if isinstance(v, float) else v for k, v in e.items()})
    print("\n== clean ==")
    for m in MODELS:
        for a in ALPHAS:
            for mode in ["fixed", "per-joint", "whole-body"]:
                e = res["clean"][m][str(a)][mode]
                print(f"{m} a={a} {mode:10s} joint {p(e['joint_cov'])} person {p(e['person_cov'])} "
                      f"median {e['median_cm'][0]:.1f} cm" + (f" wrist {e['wrist_median_cm'][0]:.1f} cm" if mode != "fixed" else ""))
    print("\n== subgroups (s, a=0.1) ==")
    for mode, g in res["subgroups"].items():
        print(mode, {k: round(v[0], 3) for k, v in g.items()})
    print("\n== shift ==")
    for sh, e in res["shift"].items():
        print(sh, "recall", round(e["recall"], 3))
        for mode in MODES:
            print("  ", mode, "stale", p(e[mode]["clean_calibration"]["joint_cov"]), p(e[mode]["clean_calibration"]["person_cov"]),
                  "| recal", {n: (round(v["joint_cov"][0], 3), round(v["person_cov"][0], 3)) for n, v in e[mode]["recalibrated"].items()})


if __name__ == "__main__":
    {"collect": run_collect, "analyze": analyze}[sys.argv[1]]()
