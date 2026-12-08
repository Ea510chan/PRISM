import warnings

import torch
import torch.nn as nn
from prism.modules.ops.transformation import apply_transform


def solve_local_rotations(Am, Bm, weights=None, weight_threshold=0):
    """Fit a rotation per batch from corresponding source and target vectors shaped (B,
    N, 3).

    Return (B, 3, 3) rotations. Weights below weight_threshold are ignored. If the SVD
    fails, retry with the first batch element's covariance, then fall back to identity
    rotations.
    """
    bs = Am.shape[0]
    if weights is None:
        weights = torch.ones_like(Am[:, :, 0])
    weights = weights.masked_fill(weights < weight_threshold, 0)
    if weights.shape != Am[:, :, 0].shape:
        weights = weights.unsqueeze(-1).expand_as(Am[:, :, 0])

    # construct weight covariance matrix
    Weight = torch.diag_embed(weights)
    H = Am.permute(0, 2, 1) @ Weight @ Bm
    # find rotation
    try:
        U, S, Vt = torch.linalg.svd(H.cpu())
    except torch.linalg.LinAlgError:
        warnings.warn("Ill-conditioned covariance in solve_local_rotations; retrying")
        try:
            U, S, Vt = torch.linalg.svd(H[:1].expand_as(H).cpu())
        except torch.linalg.LinAlgError:
            warnings.warn("Ill-conditioned covariance in solve_local_rotations; using identity")
            return torch.eye(3).unsqueeze(0).repeat(bs, 1, 1).to(H.device)
    U, S, Vt = U.to(weights.device), S.to(weights.device), Vt.to(weights.device).transpose(1,2)
    delta_UV = torch.det(Vt @ U.permute(0, 2, 1))
    eye = torch.eye(3)[None, :, :].repeat(bs, 1, 1).to(Am.device)
    eye[:, -1, -1] = delta_UV
    R = Vt @ eye @ U.permute(0, 2, 1)
    return R


def weighted_procrustes(
    src_points,
    ref_points,
    weights=None,
    weight_thresh=0.0,
    eps=1e-5,
):
    r"""Compute rigid transformation from `src_points` to `ref_points` using weighted SVD.

    Modified from [PointDSC](https://github.com/XuyangBai/PointDSC/blob/master/models/common.py).

    Args:
        src_points: torch.Tensor (B, N, 3) or (N, 3)
        ref_points: torch.Tensor (B, N, 3) or (N, 3)
        weights: torch.Tensor (B, N) or (N,) (default: None)
        weight_thresh: float (default: 0.)
        eps: float (default: 1e-5)

    Returns:
        A homogeneous matrix of shape (B, 4, 4) or (4, 4), or None if the SVD fails
        twice.
    """
    if src_points.ndim == 2:
        src_points = src_points.unsqueeze(0)
        ref_points = ref_points.unsqueeze(0)
        if weights is not None:
            weights = weights.unsqueeze(0)
        squeeze_first = True
    else:
        squeeze_first = False

    batch_size = src_points.shape[0]
    device = src_points.device
    if weights is None:
        weights = torch.ones_like(src_points[:, :, 0])
    weights = torch.where(torch.lt(weights, weight_thresh), torch.zeros_like(weights), weights)
    weights = weights / (torch.sum(weights, dim=1, keepdim=True) + eps)
    weights = weights.unsqueeze(2)  # (B, N, 1)

    src_centroid = torch.sum(src_points * weights, dim=1, keepdim=True)  # (B, 1, 3)
    ref_centroid = torch.sum(ref_points * weights, dim=1, keepdim=True)  # (B, 1, 3)
    src_points_centered = src_points - src_centroid  # (B, N, 3)
    ref_points_centered = ref_points - ref_centroid  # (B, N, 3)

    H = src_points_centered.permute(0, 2, 1) @ (weights * ref_points_centered)
    try:
        U, _, V = torch.linalg.svd(H.cpu())  # H = USV^T
    except torch.linalg.LinAlgError:
        warnings.warn("Ill-conditioned covariance in weighted_procrustes; retrying")
        try:
            U, _, V = torch.linalg.svd(H[:1].expand_as(H).cpu())
        except torch.linalg.LinAlgError:
            return None
    Ut, V = U.transpose(1, 2).to(device), V.to(device).transpose(1, 2)
    eye = torch.eye(3, device=device).unsqueeze(0).repeat(batch_size, 1, 1)
    eye[:, -1, -1] = torch.sign(torch.det(V @ Ut))
    R = V @ eye @ Ut

    # Re-orthonormalize the columns to remove numerical drift from the SVD.
    rot_0 = R[..., 0] / torch.norm(R[..., 0], dim=-1, keepdim=True)
    rot_1 = R[..., 1] - torch.sum(R[..., 1] * rot_0, dim=-1, keepdim=True) * rot_0
    rot_1 = rot_1 / torch.norm(rot_1, dim=-1, keepdim=True)
    rot_2 = R[..., 2] - torch.sum(R[..., 2] * rot_0, dim=-1, keepdim=True) * rot_0 \
                      - torch.sum(R[..., 2] * rot_1, dim=-1, keepdim=True) * rot_1
    rot_2 = rot_2 / torch.norm(rot_2, dim=-1, keepdim=True)
    R = torch.stack([rot_0, rot_1, rot_2], dim=-1)

    t = ref_centroid.permute(0, 2, 1) - R @ src_centroid.permute(0, 2, 1)
    t = t.squeeze(2)

    transform = torch.eye(4, device=device).unsqueeze(0).repeat(batch_size, 1, 1)
    transform[:, :3, :3] = R
    transform[:, :3, 3] = t
    if squeeze_first:
        transform = transform.squeeze(0)
    return transform


class WeightedProcrustes(nn.Module):
    """Fit a weighted rigid alignment to paired source and target points."""

    def __init__(self, weight_thresh=0.0, eps=1e-5):
        """Configure the minimum accepted weight and the normalization epsilon."""
        super().__init__()
        self.weight_thresh = weight_thresh
        self.eps = eps

    def forward(self, src_points, tgt_points, weights=None):
        """Fit corresponding XYZ rows with optional weights, preserving an optional
        batch axis, and return the homogeneous transform.
        """
        return weighted_procrustes(
            src_points,
            tgt_points,
            weights=weights,
            weight_thresh=self.weight_thresh,
            eps=self.eps,
        )


def score_pose_inliers(ref_points, src_points, scores, transform, radius):
    """Preserve scores for pairs whose transformed source lies strictly within radius of
    its reference and zero the others.
    """
    residuals = torch.linalg.norm(ref_points - apply_transform(src_points, transform), dim=1)
    return scores * (residuals < radius).float()
