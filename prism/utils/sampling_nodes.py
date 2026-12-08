import torch
from pytorch3d.ops import ball_query
from prism.modules.ops import apply_transform, pairwise_distance
from prism.modules.ops.knn import KNN


def node_corr_with_coarse_filtering(
    ref_nodes: torch.Tensor,
    src_nodes: torch.Tensor,
    ref_knn_points: torch.Tensor,
    src_knn_points: torch.Tensor,
    transform: torch.Tensor,
    pos_radius: float,
    src_knn_masks: torch.Tensor,
):
    """Compute source-by-reference overlap for patches padded to the same node count."""
    # Source patch points have already been transformed into the reference frame.
    src_nodes = apply_transform(src_nodes, transform)
    ref_radii = torch.linalg.norm(ref_knn_points - ref_nodes.unsqueeze(1), dim=-1).max(1)[0]
    src_radii = torch.linalg.norm(src_knn_points - src_nodes.unsqueeze(1), dim=-1).max(1)[0]
    distances = torch.sqrt(pairwise_distance(ref_nodes, src_nodes))
    intersect = ref_radii[:, None] + src_radii[None, :] + pos_radius - distances > 0
    ref_indices, src_indices = torch.nonzero(intersect, as_tuple=True)

    overlap_ratio = distances.new_zeros((len(src_nodes), len(ref_nodes)), dtype=torch.float)
    for ref_idx, src_idx in zip(ref_indices.split(20000), src_indices.split(20000)):
        _, matches, _ = ball_query(
            src_knn_points[src_idx], ref_knn_points[ref_idx], K=1, radius=pos_radius
        )
        valid = src_knn_masks[0, src_idx]
        hits = (matches > -1).squeeze(-1).float() * valid
        overlap_ratio[src_idx, ref_idx] = hits.sum(dim=-1) / (valid.sum(dim=1) + 1e-6)
    return overlap_ratio


def _sample_neighbors(points, nodes, knn, radius, nearest_node):
    """Gather one scan's patches, marking invalid points with zero and indices with -1."""
    distances, indices = knn(points, nodes)
    valid = distances <= radius
    if nearest_node is not None:
        _, owners = nearest_node(nodes, points)
        node_ids = torch.arange(nodes.shape[1], device=nodes.device)[:, None]
        valid &= owners[0, :, 0][indices] == node_ids

    patch_points = points[0][indices].masked_fill(~valid.unsqueeze(-1), 0.0)
    patch_indices = indices[0].masked_fill(~valid[0], -1)
    return patch_points, patch_indices, valid


def generate_node_attributes_from_sampling(
    velo_pts, ref_pts, gt_tform, src_points_n, ref_points_n,
    nn_r_re=5, max_nn=100, nn_intersection_r=0.6, exclusive_nn=True,
):
    """Return optional overlap (1, S, R), then src/ref patch points, indices and node masks."""
    src_count, ref_count = len(src_points_n), len(ref_points_n)
    # Padded nodes participate in exclusive point assignment and overlap computation.
    count = max(src_count, ref_count)
    src_nodes = torch.nn.functional.pad(src_points_n, (0, 0, 0, count - src_count))[None]
    ref_nodes = torch.nn.functional.pad(ref_points_n, (0, 0, 0, count - ref_count))[None]

    knn = KNN(k=max_nn, transpose_mode=True)
    nearest_node = KNN(k=1, transpose_mode=True) if exclusive_nn else None
    src_patch, src_indices, src_valid = _sample_neighbors(velo_pts, src_nodes, knn, nn_r_re, nearest_node)
    ref_patch, ref_indices, ref_valid = _sample_neighbors(ref_pts, ref_nodes, knn, nn_r_re, nearest_node)

    overlap = None
    if gt_tform is not None:
        rotation = gt_tform[:, None, :3, :3]
        translation = gt_tform[:, None, None, :3, 3]
        aligned_src_patch = src_patch @ rotation.transpose(-1, -2) + translation
        overlap = node_corr_with_coarse_filtering(
            ref_nodes[0], src_nodes[0], ref_patch[0], aligned_src_patch[0],
            gt_tform[0], nn_intersection_r, src_valid,
        )[None, :src_count, :ref_count]

    return (
        overlap,
        src_patch[:, :src_count], ref_patch[:, :ref_count],
        src_indices[:src_count], ref_indices[:ref_count],
        src_valid[0, :src_count].any(dim=-1), ref_valid[0, :ref_count].any(dim=-1),
    )
