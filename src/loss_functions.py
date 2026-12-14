import torch
import numpy as np
from sklearn.neighbors import NearestNeighbors
from scipy.interpolate import PchipInterpolator

import sparse_utils


def focal_loss(x_true, x_pred, gamma=2, alpha=0.95, total=True):
    pt_1 = torch.where(torch.eq(x_true, 1), x_pred, torch.ones_like(x_pred))
    pt_0 = torch.where(torch.eq(x_true, 0), x_pred, torch.zeros_like(x_pred))

    pt_1 = torch.clamp(pt_1, 1e-3, .999)
    pt_0 = torch.clamp(pt_0, 1e-3, .999)

    if total:
        return -torch.sum(alpha * torch.pow(1. - pt_1, gamma) * torch.log(pt_1)) - torch.sum((1-alpha) * torch.pow(pt_0, gamma) * torch.log(1. - pt_0))
    else:
        return -torch.mean(alpha * torch.pow(1. - pt_1, gamma) * torch.log(pt_1)) - torch.mean((1-alpha) * torch.pow(pt_0, gamma) * torch.log(1. - pt_0))


def weighted_bce(x_true, x_pred, alpha=0.95, total=True):
    pt_1 = torch.where(torch.eq(x_true, 1), x_pred, torch.ones_like(x_pred))
    pt_0 = torch.where(torch.eq(x_true, 0), x_pred, torch.zeros_like(x_pred))

    pt_1 = torch.clamp(pt_1, 1e-3, .999)
    pt_0 = torch.clamp(pt_0, 1e-3, .999)

    if total:
        return -torch.sum(alpha * torch.log(pt_1)) - torch.sum((1-alpha) * torch.log(1. - pt_0))
    else:
        return -torch.mean(alpha * torch.log(pt_1)) - torch.mean((1-alpha) * torch.log(1. - pt_0))


def focal_loss_sparse(x_true_c, x_pred, gamma=2, alpha=0.95, total=True):
    """Computes focal loss between two sparse tensors."""

    mask = sparse_utils.isin(x_pred.C, x_true_c)
    loss = focal_loss(mask.type(x_pred.F.dtype), x_pred.F[:,0].squeeze(), gamma, alpha, total)

    return loss


def bce_sparse(x_true_c, x_pred):
    """Computes BCE loss between two sparse tensors."""

    mask = sparse_utils.isin(x_pred.C, x_true_c)
    bce_loss = torch.nn.BCELoss(reduction='mean')
    loss = bce_loss(x_pred.F[:,0].squeeze(), mask.type(x_pred.F.dtype))

    return loss


# For evaluation only
def point2point(x_ori, x_rec, n_ori=None):
    # Check if x_rec is empty
    if x_rec.size == 0:
        return np.inf, 0, 0

    # Set x_ori as the reference. Loop over x_rec and find nearest neighbor in x_ori
    nbrsA = NearestNeighbors(n_neighbors=1, algorithm='kd_tree').fit(x_ori)
    distBA, _ = nbrsA.kneighbors(x_rec)
    mseBA = np.square(distBA).mean()
    # Set x_rec as the reference. Loop over x_ori and find nearest neighbor in x_rec
    nbrsB = NearestNeighbors(n_neighbors=1, algorithm='kd_tree').fit(x_rec)
    distAB, _ = nbrsB.kneighbors(x_ori)
    mseAB = np.square(distAB).mean()
    # Symmetric total mse
    mse_sym = np.maximum(mseBA, mseAB)

    return mse_sym, mseAB, mseBA


# For evaluation only
def point2plane(x_ori, x_rec, n_ori):
    # Check if x_rec is empty
    if x_rec.size == 0:
        return np.inf, 0, 0

    # Set x_ori as the reference. Loop over x_rec and find nearest neighbor in x_ori
    nbrsA = NearestNeighbors(n_neighbors=1, algorithm='kd_tree').fit(x_ori)
    idxBA = np.squeeze(nbrsA.kneighbors(x_rec, return_distance=False))
    distBA = np.sum((x_ori[idxBA] - x_rec) * n_ori[idxBA], axis=1)
    mseBA = np.square(distBA).mean()
    # Set x_rec as the reference. Loop over x_ori and find nearest neighbor in x_rec
    nbrsB = NearestNeighbors(n_neighbors=1, algorithm='kd_tree').fit(x_rec)
    idxAB = np.squeeze(nbrsB.kneighbors(x_ori, return_distance=False))
    distAB = np.sum((x_rec[idxAB] - x_ori) * n_ori, axis=1)
    mseAB = np.square(distAB).mean()
    # Symmetric total mse
    mse_sym = np.maximum(mseBA, mseAB)

    return mse_sym, mseAB, mseBA


def psnr(mse, peak_value, geo=True):
    if mse == 0:
        return float("inf")
    elif np.isinf(mse):
        return 0

    if geo:
        return 10 * np.log10(3 * np.square(peak_value) / mse)
    else:
        return 10 * np.log10(np.square(peak_value) / mse)


def get_metrics(topk_metric='d1'):

    if topk_metric.lower() == 'd2':
        geo_p2p = point2plane
    else:
        geo_p2p = point2point
        
    return geo_p2p


def bj_delta(R1, PSNR1, R2, PSNR2, mode=0):
    lR1 = np.log(R1)
    lR2 = np.log(R2)

    # find integral
    if mode == 0:
        # spline fit
        spline1 = PchipInterpolator(lR1, PSNR1)
        spline2 = PchipInterpolator(lR2, PSNR2)

        # integration interval
        min_int = max(min(lR1), min(lR2))
        max_int = min(max(lR1), max(lR2))

        # indefinite integral of both polynomial curves
        int1 = spline1.integrate(min_int, max_int)
        int2 = spline2.integrate(min_int, max_int)

        # find avg diff between the areas to obtain the final measure
        avg_diff = (int2 - int1) / (max_int - min_int)
    else:
        # rate method: sames as previous one but with inverse order
        spline1 = PchipInterpolator(PSNR1, lR1)
        spline2 = PchipInterpolator(PSNR2, lR2)

        # integration interval
        min_int = max(min(PSNR1), min(PSNR2))
        max_int = min(max(PSNR1), max(PSNR2))

        # indefinite interval of both polynomial curves
        int1 = spline1.integrate(min_int, max_int)
        int2 = spline2.integrate(min_int, max_int)

        # find avg diff between the areas to obtain the final measure
        avg_exp_diff = (int2 - int1) / (max_int - min_int)
        avg_diff = (np.exp(avg_exp_diff) - 1) * 100

    return avg_diff
