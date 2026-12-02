import numpy as np
from track1_fmr.fixture_plane import predict
from track1_fmr.rigid_patch import project


def test_planar_transfer_generalizes_to_unseen_rays_and_scale():
    rng=np.random.default_rng(73)
    xy=rng.uniform(-1.,1.,(40,2))
    points=np.column_stack((xy,4+xy[:,0]*.4))
    k=np.array([[300.,0,320],[0,300,180],[0,0,1]])
    poses=[np.column_stack((np.eye(3),t)) for t in ([0,0,0],[.3,.03,0],[-.1,.4,.15])]
    a,b,c=[project(points,v,k)[0] for v in poses]
    for scale in (1.,17.):
        scaled=[np.column_stack((v[:,:3],scale*v[:,3])) for v in poses]
        prediction=predict(a[:30],b[:30],a[30:],k,{0:scaled})
        np.testing.assert_allclose(prediction['mixed'],c[30:],atol=1e-8)
    assert not predict(a[:30],a[:30],a[30:],k,{0:[poses[0]]*3})
