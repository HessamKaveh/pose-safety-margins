"""Conformal safety margins for 2D keypoints, independent of the pose model.

A calibration turns each predicted joint into a disc of radius r (pixels) with the guarantee

    per-joint   P(true joint inside its disc)              >= 1 - alpha   (for each joint type and confidence group)
    whole-body  P(all labelled joints of a person inside)  >= 1 - alpha

on new data that is exchangeable with the calibration data, conditional on the person being detected.

Inputs are flat arrays over labelled (person, joint) pairs:
    err     distance (px) between predicted and true joint
    h       height (px) of the person's box, so margins scale with the person's size in the image
    joint   joint index 0..16 (COCO order)
    conf    the pose model's own keypoint confidence in [0, 1]
    person  person id (only needed for whole-body)

Scores are scale-normalised errors e / h. Low-confidence joints get larger discs through confidence bins:
  per-joint  : Mondrian split conformal, one quantile per (joint, confidence bin).
  whole-body : a scale table u[joint, bin] (median e / h) is fitted on one half of the calibration people,
               the score  max_j  e_j / (h u_j)  is calibrated on the other half; radius_j = q h u_j.
"""
import json

import numpy as np

N_JOINTS = 17
JOINTS = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
          "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
MODES = ("per-joint", "whole-body")


def cp_quantile(scores, alpha):
    """Finite-sample conformal quantile: the ceil((n+1)(1-alpha))-th smallest score (inf if n is too small)."""
    scores = np.asarray(scores, np.float64)
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if n == 0 or k > n:
        return np.inf
    return float(np.partition(scores, k - 1)[k - 1])


def _bin(conf, joint, edges):
    """Confidence bin of each joint (0 = least confident)."""
    out = np.zeros(len(conf), np.int64)
    for j in range(N_JOINTS):
        k = joint == j
        if k.any():
            out[k] = np.searchsorted(edges[j], conf[k], side="right")
    return out


class Calibration:
    """Fitted conformal margins. Use `fit` on your own labelled data, or `load` a shipped calibration."""

    def __init__(self, mode, alpha, edges, q, scale=None, meta=None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode, self.alpha = mode, float(alpha)
        self.edges = np.asarray(edges, np.float64)            # (17, n_bins - 1)
        self.q = np.asarray(q, np.float64)                    # per-joint: (17, n_bins); whole-body: scalar
        self.scale = None if scale is None else np.asarray(scale, np.float64)   # whole-body: (17, n_bins)
        self.meta = dict(meta or {})

    # ------------------------------------------------------------------ fitting
    @classmethod
    def fit(cls, err, h, joint, conf, person=None, alpha=0.1, mode="whole-body", n_bins=3, seed=0, meta=None):
        err, h, conf = (np.asarray(a, np.float64) for a in (err, h, conf))
        joint = np.asarray(joint, np.int64)
        s = err / h
        edges = np.stack([np.quantile(conf[joint == j], np.linspace(0, 1, n_bins + 1)[1:-1])
                          if (joint == j).any() else np.full(n_bins - 1, 0.5) for j in range(N_JOINTS)])
        b = _bin(conf, joint, edges)
        meta = dict(meta or {}, n_joints=int(len(err)), n_bins=n_bins)
        if mode == "per-joint":
            q = np.array([[cp_quantile(s[(joint == j) & (b == g)], alpha) for g in range(n_bins)]
                          for j in range(N_JOINTS)])
            return cls(mode, alpha, edges, q, meta=meta)
        if person is None:
            raise ValueError("whole-body calibration needs `person`")
        person = np.asarray(person)
        ids = np.unique(person)
        half = np.isin(person, np.random.default_rng(seed).permutation(ids)[: len(ids) // 2])
        scale = np.ones((N_JOINTS, n_bins))
        fallback = np.median(s[half]) if half.any() else 1.0
        for j in range(N_JOINTS):
            for g in range(n_bins):
                k = half & (joint == j) & (b == g)
                scale[j, g] = np.median(s[k]) if k.sum() >= 10 else fallback
        r = s / scale[joint, b]
        rest = ~half
        _, inv = np.unique(person[rest], return_inverse=True)
        per_person = np.zeros(inv.max() + 1 if len(inv) else 0)
        np.maximum.at(per_person, inv, r[rest])
        meta["n_people"] = int(len(per_person))
        return cls(mode, alpha, edges, cp_quantile(per_person, alpha), scale=scale, meta=meta)

    # ------------------------------------------------------------------ prediction
    def radius(self, h, conf):
        """Radius (px) for every joint. h: (P,) box heights, conf: (P, 17) keypoint confidences -> (P, 17)."""
        h = np.asarray(h, np.float64).reshape(-1, 1)
        conf = np.asarray(conf, np.float64).reshape(len(h), N_JOINTS)
        joint = np.broadcast_to(np.arange(N_JOINTS), conf.shape).ravel()
        b = _bin(conf.ravel(), joint, self.edges).reshape(conf.shape)
        J = np.arange(N_JOINTS)[None, :]
        if self.mode == "per-joint":
            return self.q[J, b] * h
        return self.q * self.scale[J, b] * h

    def radius_flat(self, h, joint, conf):
        """Radius for flat (labelled-joint) arrays, as passed to `fit`."""
        h, conf = np.asarray(h, np.float64), np.asarray(conf, np.float64)
        joint = np.asarray(joint, np.int64)
        b = _bin(conf, joint, self.edges)
        if self.mode == "per-joint":
            return self.q[joint, b] * h
        return self.q * self.scale[joint, b] * h

    # ------------------------------------------------------------------ io
    def to_dict(self):
        return dict(mode=self.mode, alpha=self.alpha, edges=self.edges.tolist(),
                    q=self.q.tolist() if self.q.ndim else float(self.q),
                    scale=None if self.scale is None else self.scale.tolist(), meta=self.meta)

    @classmethod
    def from_dict(cls, d):
        return cls(d["mode"], d["alpha"], d["edges"], d["q"], d.get("scale"), d.get("meta"))

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def __repr__(self):
        return f"Calibration(mode={self.mode!r}, alpha={self.alpha}, model={self.meta.get('model')!r})"
