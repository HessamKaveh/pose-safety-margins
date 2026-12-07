import numpy as np
import pytest

from posemargins import Calibration, Person, cp_quantile, draw, to_metric
from posemargins.data import box_iou, match


def synth(n_people, rng):
    """People with 17 joints; error grows as confidence drops (as in a real pose model)."""
    person = np.repeat(np.arange(n_people), 17)
    joint = np.tile(np.arange(17), n_people)
    conf = rng.uniform(0.05, 1.0, len(person))
    h = np.repeat(rng.uniform(50, 400, n_people), 17)
    err = h * 0.02 * rng.exponential(size=len(person)) / conf
    return err, h, joint, conf, person


@pytest.mark.parametrize("mode", ["per-joint", "whole-body"])
@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.2])
def test_coverage_guarantee(mode, alpha):
    rng = np.random.default_rng(0)
    covs = []
    for _ in range(30):
        cal = Calibration.fit(*synth(600, rng), alpha=alpha, mode=mode)
        err, h, joint, conf, person = synth(1000, rng)
        inside = err <= cal.radius_flat(h, joint, conf)
        covs.append(inside.mean() if mode == "per-joint" else inside.reshape(-1, 17).all(1).mean())
    assert np.mean(covs) >= 1 - alpha - 0.01
    assert np.mean(covs) <= 1 - alpha + 0.04          # and not trivially wide


def test_low_confidence_gets_larger_disc():
    cal = Calibration.fit(*synth(2000, np.random.default_rng(1)), alpha=0.1, mode="whole-body")
    r = cal.radius(np.array([100.0, 100.0]), np.stack([np.full(17, 0.95), np.full(17, 0.1)]))
    assert (r[1] > r[0]).all()
    r2 = cal.radius(np.array([200.0]), np.full((1, 17), 0.95))
    np.testing.assert_allclose(r2[0], 2 * r[0])       # margins scale with the person's size


def test_radius_matches_flat(tmp_path):
    err, h, joint, conf, person = synth(500, np.random.default_rng(2))
    for mode in ("per-joint", "whole-body"):
        cal = Calibration.fit(err, h, joint, conf, person, mode=mode)
        np.testing.assert_allclose(cal.radius(h[::17], conf.reshape(-1, 17)).ravel(), cal.radius_flat(h, joint, conf))
        cal.save(tmp_path / "c.json")
        back = Calibration.load(tmp_path / "c.json")
        np.testing.assert_allclose(back.radius_flat(h, joint, conf), cal.radius_flat(h, joint, conf))


def test_cp_quantile_matches_study():
    s = np.arange(1, 10, dtype=float)
    assert cp_quantile(s, 0.1) == 9.0 and cp_quantile(s[:5], 0.1) == np.inf


def test_matching():
    gt = np.float32([[0, 0, 10, 10], [20, 20, 40, 40]])
    det = np.float32([[21, 21, 40, 41], [100, 100, 110, 110], [0, 1, 10, 10]])
    assert box_iou(gt, det).shape == (2, 3)
    assert sorted(match(gt, det)) == [(0, 2), (1, 0)]
    assert match(gt, det[:0]) == []


def test_person_and_metric():
    k = np.zeros((17, 2)); k[:, 0] = np.arange(17) * 10 + 5; k[:, 1] = 20
    p = Person(np.float32([0, 0, 200, 100]), 0.9, k, np.ones(17), np.full(17, 4.0))
    assert p.contains((7, 21)) and not p.contains((7, 40))
    assert p.min_distance((5, 20)) == pytest.approx(-4.0)
    depth = np.full((100, 200), 2.0, np.float32)
    np.testing.assert_allclose(to_metric(p.radius, k, depth, fx=400.0), 4.0 * 2.0 / 400.0)
    img = np.zeros((100, 200, 3), np.uint8)
    assert draw(img, [p]).shape == img.shape
