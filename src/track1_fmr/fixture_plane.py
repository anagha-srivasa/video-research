"""Spatially cross-validated plane transfer under discrete pose timing hypotheses."""
import numpy as np


def relative(first, other):
    rotation = other[:, :3] @ first[:, :3].T
    return rotation, other[:, 3] - rotation @ first[:, 3]


def rays(pixels, k):
    return np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(k).T


def fit_plane(first, second, k, poses):
    """Fit inverse depth a.x to the two-view collinearity equations."""
    x, y = rays(first, k), rays(second, k)
    r, t = relative(*poses[:2])
    lhs = np.cross(y, t)[:, :, None] * x[:, None, :]
    rhs = -np.cross(y, x @ r.T)
    weights = np.ones(len(x))
    for _ in range(3):
        a, _, rank, _ = np.linalg.lstsq((weights[:, None, None]*lhs).reshape(-1, 3),
                                        (weights[:, None]*rhs).ravel(), rcond=1e-8)
        if rank < 3:
            return None
        pred = transfer(first, k, poses[0], poses[1], a)
        err = np.linalg.norm(pred-second, axis=1)
        weights = np.where(np.isfinite(err), 1/np.sqrt(np.maximum(1.,err)), 0.)
    return a


def transfer(pixels, k, first, other, plane):
    x = rays(pixels,k)
    r,t = relative(first, other)
    inv_depth = x @ plane
    homogeneous = (x @ r.T + inv_depth[:,None]*t) @ k.T
    result = np.full((len(x),2),np.nan)
    good = (inv_depth>0) & (homogeneous[:,2]>1e-8)
    result[good] = homogeneous[good,:2]/homogeneous[good,2:]
    return result


def predict(first, second, target_first, k, candidates):
    """Score pose offsets on held-out peers and mix their third-view projections."""
    if len(first)<8:
        return {}
    order=np.argsort(first[:,0],kind='stable')
    folds=np.empty(len(first),int)
    folds[order]=np.arange(len(first))%2
    predictions,losses={},{}
    for offset,poses in candidates.items():
        loss=[]
        for fold in (0,1):
            train=folds!=fold
            a=fit_plane(first[train],second[train],k,poses)
            errors=np.full(sum(~train),10.)
            if a is not None:
                uv=transfer(first[~train],k,poses[0],poses[1],a)
                errors=np.minimum(10.,np.nan_to_num(np.linalg.norm(uv-second[~train],axis=1),nan=10.))
            loss.extend(errors)
        a=fit_plane(first,second,k,poses)
        if a is None:
            continue
        predictions[offset]=transfer(target_first,k,poses[0],poses[2],a)
        losses[offset]=float(np.mean(loss))
    if not predictions:
        return {}
    offsets=list(predictions)
    stack=np.stack([predictions[i] for i in offsets])
    prior=np.array([2. if i==0 else 1. for i in offsets])
    evidence=np.exp(-np.array([losses[i] for i in offsets]))

    def blend(weights):
        weights=weights[:,None]*np.isfinite(stack).all(axis=2)
        total=weights.sum(axis=0)
        mixed=np.full((len(target_first),2),np.nan)
        ok=total>0
        mixed[ok]=(weights[:,:,None]*np.nan_to_num(stack)).sum(axis=0)[ok]/total[ok,None]
        return mixed

    mixed=blend(prior*evidence)
    return dict(mixed=mixed,fixed=blend(prior),selected=predictions[min(losses,key=losses.get)],
                nominal=predictions.get(0,np.full_like(mixed,np.nan)),losses=losses)
