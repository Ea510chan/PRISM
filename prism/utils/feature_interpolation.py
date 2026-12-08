import torch


def interpolate_original_point_features(xyz, xyz_fine, feat_fine, k, dis_thres):
    """Interpolate fine descriptors at original XYZ positions by inverse distance.

    Use the k nearest fine points within dis_thres. Return interpolated features and a
    boolean mask identifying queries with no neighbor inside that cutoff.
    """
    dist = torch.cdist(xyz, xyz_fine)  # (N, M)
    dist, idx = torch.topk(dist, k, dim=-1, largest=False, sorted=True)  # (N, k)
    feat_fine = feat_fine[idx]  # (N, k, D)

    invalid_neighbor_mask = dist > dis_thres
    invalid_query_mask = (dist <= dis_thres).sum(1) <= 0

    # Inverse-distance weights over the valid neighbors.
    dist_recip = (1.0 / (dist + 1e-8)) * (~invalid_neighbor_mask)  # (N, k)
    norm = torch.sum(dist_recip, dim=-1, keepdim=True) + 1e-8  # (N, 1)
    weight = dist_recip / norm  # (N, k)

    interpolated_feats = torch.einsum('mn, mnd -> md', weight, feat_fine)
    return interpolated_feats, invalid_query_mask
