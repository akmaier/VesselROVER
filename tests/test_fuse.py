import numpy as np

from vesselrover import fuse_cine, majority_vote, metrics


def test_majority_vote_quorum():
    a = np.zeros((5, 5), bool); a[2, 2] = a[2, 3] = True
    b = np.zeros((5, 5), bool); b[2, 2] = True
    c = np.zeros((5, 5), bool); c[2, 2] = True
    out = majority_vote([a, b, c], min_island=0)
    assert out[2, 2] and not out[2, 3]          # 3/3 kept, 1/3 dropped


def test_union_and_intersection():
    a = np.zeros((3, 3), bool); a[0, 0] = True
    b = np.zeros((3, 3), bool); b[0, 1] = True
    assert majority_vote([a, b], quorum=1, min_island=0).sum() == 2   # union
    assert majority_vote([a, b], quorum=2, min_island=0).sum() == 0   # intersection


def test_min_island_cleanup():
    a = np.zeros((10, 10), bool); a[0, 0] = True; a[4:8, 4:8] = True
    out = majority_vote([a, a, a], min_island=5)
    assert not out[0, 0] and out[5, 5]          # tiny island dropped, block kept


def test_metrics():
    a = np.zeros((4, 4), bool); a[1:3, 1:3] = True
    assert metrics.dice(a, a) == 1.0 and metrics.iou(a, a) == 1.0
    assert 0.0 <= metrics.cl_dice(a, a) <= 1.0
    assert np.isnan(metrics.adjacent_frame_iou([a]))
    assert metrics.adjacent_frame_iou([a, a]) == 1.0


def test_fuse_cine():
    a = np.zeros((3, 3), bool); a[1, 1] = True
    out = fuse_cine([[a, a, a], [a, a, a]], min_island=0)
    assert len(out) == 2 and out[0][1, 1]
