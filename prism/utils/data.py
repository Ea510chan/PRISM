from functools import partial
import numpy as np
import torch
from prism.modules.ops import grid_subsample, radius_search
from prism.utils.torch import build_dataloader, to_cuda


def precompute_subsample(
    points,
    lengths,
    num_stages,
    voxel_size,
    num_neighbors,
    subsample_ratio,
    max_points=None,
):
    """Return per-stage stacked point clouds and scan lengths for the voxel pyramid.

    If max_points is set, randomly cap each scan at the coarsest stage. This cap
    supports a single reference/source pair.
    """
    assert num_stages == len(num_neighbors)

    points_list = []
    lengths_list = []
    # grid subsampling
    for i in range(num_stages):
        if i > 0:
            points, lengths = grid_subsample(points, lengths, voxel_size=voxel_size)
        points_list.append(points)
        lengths_list.append(lengths)
        voxel_size *= subsample_ratio  # 2 for 3DMatch, 2.5 for KITTI

    # Limit the coarse-level ref/src point counts before the tensors are moved
    # to CUDA to bound the memory of coarse matching, while keeping the finer
    # levels intact for feature extraction and fine matching.
    if max_points is not None:
        if not isinstance(max_points, int) or max_points <= 0:
            raise ValueError('max_points must be a positive integer or None.')
        if len(lengths_list[-1]) != 2:
            raise ValueError('max_points currently supports registration pairs only.')

        ref_length, src_length = [int(x) for x in lengths_list[-1]]
        if ref_length > max_points or src_length > max_points:
            coarse_points = points_list[-1]
            ref_points = coarse_points[:ref_length]
            src_points = coarse_points[ref_length : ref_length + src_length]

            if ref_length > max_points:
                ref_indices = torch.randperm(ref_length)[:max_points]
                ref_points = ref_points[ref_indices]
                ref_length = max_points
            if src_length > max_points:
                src_indices = torch.randperm(src_length)[:max_points]
                src_points = src_points[src_indices]
                src_length = max_points

            points_list[-1] = torch.cat([ref_points, src_points], dim=0)
            lengths_list[-1] = lengths_list[-1].new_tensor(
                [ref_length, src_length]
            )

    return {
        'points': points_list,
        'lengths': lengths_list,
    }


def precompute_neighbors(points_list, lengths_list, num_stages, num_neighbors):
    """Return within-stage, downsampling and upsampling neighbor indices for a stacked
    reference/source pyramid.
    """

    neighbors_list = []
    subsampling_list = []
    upsampling_list = []

    # knn search
    for i in range(num_stages):
        cur_points = points_list[i]
        cur_lengths = lengths_list[i]
        neighbors = radius_search(
            cur_points,
            cur_points,
            cur_lengths,
            cur_lengths,
            num_neighbors[i],
        )
        neighbors_list.append(neighbors)

        if i < num_stages - 1:
            sub_points = points_list[i + 1]
            sub_lengths = lengths_list[i + 1]

            subsampling = radius_search(
                sub_points,
                cur_points,
                sub_lengths,
                cur_lengths,
                num_neighbors[i],
            )
            subsampling_list.append(subsampling)

            upsampling = radius_search(
                cur_points,
                sub_points,
                cur_lengths,
                sub_lengths,
                1,
            )
            upsampling_list.append(upsampling)
    return {
        'neighbors': neighbors_list,
        'subsampling': subsampling_list,
        'upsampling': upsampling_list,
    }


def gpu_batch(batch, cfg):
    """Move a collated pair to CUDA and attach within-scale and cross-scale neighbor
    indices for the backbone.
    """
    batch = to_cuda(batch)
    batch.update(
        precompute_neighbors(
            batch["points"],
            batch["lengths"],
            cfg.backbone.num_stages,
            cfg.backbone.num_neighbors,
        )
    )
    return batch


def registration_collate_fn_stack_mode(
    data_dicts,
    num_stages,
    voxel_size,
    num_neighbors,
    subsample_ratio,
    max_points=None,
):
    r"""Collate function for registration in stack mode.

    Points are organized in the following order: [ref_1, ..., ref_B, src_1, ..., src_B].

    Args:
        data_dicts (List[Dict])
        num_stages (int)
        voxel_size (float)
        num_neighbors (List[int])
        max_points (Optional[int]): maximum ref/src points at the coarsest stage
    Returns:
        collated_dict (Dict)
    """
    batch_size = len(data_dicts)
    # merge data with the same key from different samples into a list
    collated_dict = {}
    for data_dict in data_dicts:
        for key, value in data_dict.items():
            if isinstance(value, np.ndarray):
                value = torch.from_numpy(value)
            if key not in collated_dict:
                collated_dict[key] = []
            collated_dict[key].append(value)

    # [ref_points, src_points] -> points, lengths
    points_list = collated_dict.pop('ref_points') + collated_dict.pop('src_points')
    lengths = torch.LongTensor([points.shape[0] for points in points_list])
    points = torch.cat(points_list, dim=0)

    if batch_size == 1:
        # remove wrapping brackets if batch_size is 1
        for key, value in collated_dict.items():
            collated_dict[key] = value[0]

    collated_dict.update(
        precompute_subsample(
            points,
            lengths,
            num_stages,
            voxel_size,
            num_neighbors,
            subsample_ratio,
            max_points=max_points,
        )
    )
    return collated_dict


def build_dataloader_stack_mode(
    dataset,
    collate_fn,
    num_stages,
    voxel_size,
    num_neighbors,
    subsample_ratio,
    batch_size=1,
    num_workers=1,
    shuffle=False,
    max_points=None,
):
    """Build a loader whose collator stacks scans and optionally constructs the voxel
    pyramid with the supplied stage settings.
    """
    dataloader = build_dataloader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        collate_fn=partial(
            collate_fn,
            num_stages=num_stages,
            voxel_size=voxel_size,
            num_neighbors=num_neighbors,
            subsample_ratio=subsample_ratio,
            max_points=max_points,
        ),
    )
    return dataloader
