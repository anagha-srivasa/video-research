import numpy as np
from track1_fmr.rigid_patch import project, triangulate


def test_scale_gauge_and_rotation_only_abstention():
    points = np.array([[.2, .1, 4.], [.4, -.7, 6.]])
    k = np.diag([300., 300., 1.])
    first = np.eye(4)[:3]
    second = first.copy()
    second[0, 3] = .6
    a = project(points, first, k)[0]
    b = project(points, second, k)[0]
    for scale in (1., 7.):
        pose = second.copy()
        pose[:, 3] *= scale
        found, valid = triangulate(a, b, [first, pose], k)
        assert valid.all()
        np.testing.assert_allclose(found, scale*points)
    rotation = first.copy()
    rotation[:, :3] = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    b = project(points, rotation, k)[0]
    found, valid = triangulate(a, b, [first, rotation], k)
    assert not valid.any()
    assert np.isnan(found).all()
