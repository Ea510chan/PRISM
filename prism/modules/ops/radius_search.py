import torch
from prism import ext


def knnquery_heap(k, support, query):
    """Return (B, N_query, k) support indices for batched XYZ queries using the CUDA
    heap search.
    """
    batch, n, _ = support.shape
    m = query.shape[1]
    indices = torch.zeros((batch, m, k), device=support.device, dtype=torch.int32)
    distances = support.new_zeros((batch, m, k))
    ext.knnquery_heap_cuda(batch, n, m, k, support, query, indices, distances)
    return indices.long()


def radius_search(q_points, s_points, q_lengths, s_lengths, num_neighbors):
    r"""Computes k nearest neighbors for a batch of q_points and s_points.

    This function is implemented on GPU.

    Args:
        q_points (Tensor): the query points (N, 3)
        s_points (Tensor): the support points (M, 3)
        q_lengths (Tensor): the list of lengths of batch elements in q_points
        s_lengths (Tensor): the list of lengths of batch elements in s_points
        num_neighbors (int): number of neighbors

    Returns:
        neighbors (Tensor): the k nearest neighbors of q_points in s_points (N, k).
    """
    q_pcd1 = q_points[:q_lengths[0]].unsqueeze(0)
    q_pcd2 = q_points[q_lengths[0]:].unsqueeze(0)

    s_pcd1 = s_points[:s_lengths[0]].unsqueeze(0)
    s_pcd2 = s_points[s_lengths[0]:].unsqueeze(0)

    ind_local1 = knnquery_heap(num_neighbors, s_pcd1, q_pcd1)
    ind_local2 = knnquery_heap(num_neighbors, s_pcd2, q_pcd2)

    ind_local2 = ind_local2 + s_lengths[0]
    index = torch.cat([ind_local1, ind_local2], 1)

    return index.squeeze(0)
