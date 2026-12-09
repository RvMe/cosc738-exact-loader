import numpy as np

from exactload import geometry as G
from exactload.synth import arc_curve, helix
from exactload.windows import load_window_file


def _curve():
    pts = helix(np.array([1.0, 2.0, 3.0]), radius=5.0, pitch=12.0, length_mm=90.0)
    return G.resample_arclength(pts, 0.5)


def test_resample_spacing():
    s = _curve()
    assert len(s) > 64
    d = np.linalg.norm(np.diff(s, axis=0), axis=1)
    # chord length <= arc step, and close to it for a smooth curve
    assert d.max() <= 0.5 + 1e-9
    assert d.min() > 0.49


def test_resample_straight_line_exact():
    p = np.array([[0, 0, 0], [3, 0, 0], [3, 4, 0.0]])
    s = G.resample_arclength(p, 0.5)
    assert len(s) == 15  # length 7 -> 0..7 step 0.5
    np.testing.assert_allclose(s[6], [3, 0, 0], atol=1e-12)
    np.testing.assert_allclose(s[-1], [3, 4, 0], atol=1e-12)


def test_frames_orthonormal():
    for pts in (_curve(), G.resample_arclength(arc_curve(np.zeros(3)), 0.5)):
        t, n, b = G.build_frames(pts)
        err = 0.0
        for u, v in ((t, t), (n, n), (b, b)):
            err = max(err, np.abs((u * v).sum(1) - 1.0).max())
        for u, v in ((t, n), (t, b), (n, b)):
            err = max(err, np.abs((u * v).sum(1)).max())
        # right-handed
        err = max(err, np.abs(np.cross(t, n) - b).max())
        assert err <= 1e-9


def _transport(n_i, t_i, t_j):
    """Rotate n_i by the minimal rotation taking t_i to t_j (Rodrigues)."""
    axis = np.cross(t_i, t_j)
    s = np.linalg.norm(axis)
    c = float(t_i @ t_j)
    if s < 1e-15:
        return n_i
    k = axis / s
    return n_i * c + np.cross(k, n_i) * s + k * (k @ n_i) * (1 - c)


def test_frames_rotation_minimising():
    pts = _curve()
    t, n, b = G.build_frames(pts)
    twist = []
    for i in range(len(pts) - 1):
        nt = _transport(n[i], t[i], t[i + 1])
        # signed angle of n[i+1] relative to the transported normal, about t[i+1]
        ang = np.arctan2(n[i + 1] @ np.cross(t[i + 1], nt), n[i + 1] @ nt)
        twist.append(ang)
    twist = np.abs(np.array(twist))
    assert twist.max() < 1e-3  # rad per 0.5 mm step; Frenet frame of this helix twists ~0.04 rad/step


def test_frenet_would_twist():
    """Sanity: the helix has torsion, so a non-RM frame rotates; our twist is far smaller."""
    pts = _curve()
    t, n, b = G.build_frames(pts)
    # total rotation of N about the tangent relative to the initial frame is not forced to zero;
    # the RMF is characterised by zero *incremental* twist, checked above.  Here we check the
    # normal does not stay constant in world space (frame genuinely propagates).
    assert np.linalg.norm(n[-1] - n[0]) > 0.1


def test_window_starts():
    assert G.window_starts(65) == [0]
    assert G.window_starts(96) == [0, 32]
    assert G.window_starts(160) == [0, 32, 64, 96]
    assert G.window_starts(63) == []


def test_grid_roundtrip(synth_dir):
    import json
    ent = json.loads((synth_dir / "windows.jsonl").read_text().splitlines()[0])
    w = load_window_file(synth_dir / ent["file"])
    for theta in (0.0, 30.0):
        g = G.build_grid64(w, theta)
        assert g["grid"].dtype == np.float64
        idx_full = G.denormalise_index(g["grid"], w["roi_shape_zyx"]) + w["roi_offset_zyx"][::-1]
        world_back = G.index_to_world(idx_full, w["origin"], w["direction"], w["spacing_xyz"])
        assert np.abs(world_back - g["world"]).max() <= 1e-9
        # normalised -> voxel index: also directly against the ROI-relative index
        idx_roi = G.denormalise_index(g["grid"], w["roi_shape_zyx"])
        assert np.abs(idx_roi - g["idx_roi"]).max() <= 1e-9
        assert g["valid"].all()  # synthetic ROI contains the whole grid
        assert g["grid"].min() >= -1.0 and g["grid"].max() <= 1.0


def test_grid_axes_layout():
    # world[s,i,j] = c + o_j n + o_i b
    c = np.zeros((2, 3))
    N = np.tile([1.0, 0, 0], (2, 1))
    B = np.tile([0, 1.0, 0], (2, 1))
    w = G.cpr_world(c, N, B, 0.0)
    assert w.shape == (2, 40, 40, 3)
    np.testing.assert_allclose(w[0, 0, 39], [19.5 * 0.5, -19.5 * 0.5, 0])
    w30 = G.cpr_world(c, N, B, 30.0)
    th = np.deg2rad(30)
    n = np.array([np.cos(th), np.sin(th), 0])
    b = np.array([-np.sin(th), np.cos(th), 0])
    np.testing.assert_allclose(w30[1, 3, 7], (7 - 19.5) * 0.5 * n + (3 - 19.5) * 0.5 * b, atol=1e-12)
