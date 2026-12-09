import numpy as np
import pytest

from conftest import REAL_ROOT
from exactload.vtkio import read_vtk_polydata, write_vtk_polydata


def test_roundtrip_synthetic(tmp_path):
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(30, 3)).astype(np.float32)
    cells = [np.arange(0, 10), np.arange(8, 20), np.arange(20, 30)]
    p = tmp_path / "x.vtk"
    write_vtk_polydata(p, pts, cells)
    pts2, cells2 = read_vtk_polydata(p)
    assert pts2.shape == (30, 3)
    np.testing.assert_array_equal(pts2, pts.astype(np.float64))
    assert len(cells2) == 3
    for a, b in zip(cells, cells2):
        np.testing.assert_array_equal(a, b)


def test_real_case7_left():
    p = REAL_ROOT / "centerlines_reference" / "7.coronary_left_centerline.vtk"
    if not p.exists():
        pytest.skip("real data not available")
    pts, cells = read_vtk_polydata(p)
    assert pts.shape == (823, 3)
    # "LINES 14 835": 14 offsets -> 13 polyline cells, 835 connectivity entries
    assert len(cells) == 13
    assert sum(len(c) for c in cells) == 835
    assert max(int(c.max()) for c in cells) == 822 and min(int(c.min()) for c in cells) == 0
    assert np.isfinite(pts).all()
    # consecutive points of a cell are close (mm scale), proving the layout is parsed right
    for c in cells:
        step = np.linalg.norm(np.diff(pts[c], axis=0), axis=1)
        assert step.max() < 5.0


def test_ascii_variant(tmp_path):
    p = tmp_path / "a.vtk"
    p.write_text("# vtk DataFile Version 5.1\nvtk output\nASCII\nDATASET POLYDATA\nPOINTS 4 float\n"
                 "0 0 0 1 0 0 2 0 0 3 0 0\nLINES 3 6\nOFFSETS vtktypeint64\n0 2 6\n"
                 "CONNECTIVITY vtktypeint64\n0 1 0 1 2 3\nPOINT_DATA 4\nFIELD FieldData 1\n")
    pts, cells = read_vtk_polydata(p)
    assert pts.shape == (4, 3) and len(cells) == 2
    np.testing.assert_array_equal(cells[1], [0, 1, 2, 3])
