"""Load pairs indexed by the KITTI and nuScenes releases."""

import pickle
import random

import numpy as np
from torch.utils.data import Dataset

from prism.utils.data import (
    build_dataloader_stack_mode,
    registration_collate_fn_stack_mode,
)
from prism.utils.pointcloud import random_sample_rotation


def augment_pair(ref, src, transform, cfg):
    """Jitter, rotate, scale and shift the two scans, returning both augmented clouds
    and their updated source-to-reference pose.
    """
    rotation, translation = transform[:3, :3], transform[:3, 3]
    ref = ref + (np.random.rand(*ref.shape) - 0.5) * cfg.augmentation_noise
    src = src + (np.random.rand(*src.shape) - 0.5) * cfg.augmentation_noise
    aug_rotation = random_sample_rotation(cfg.augmentation_rotation)
    if random.random() > 0.5:
        ref = ref @ aug_rotation.T
        rotation = aug_rotation @ rotation
        translation = aug_rotation @ translation
    else:
        src = src @ aug_rotation.T
        rotation = rotation @ aug_rotation.T
    scale = random.uniform(cfg.augmentation_min_scale, cfg.augmentation_max_scale)
    ref_shift = np.random.uniform(-cfg.augmentation_shift, cfg.augmentation_shift, 3)
    src_shift = np.random.uniform(-cfg.augmentation_shift, cfg.augmentation_shift, 3)
    updated = np.eye(4)
    updated[:3, :3] = rotation
    updated[:3, 3] = -(src_shift[None, :] @ rotation.T) + translation * scale + ref_shift
    return ref * scale + ref_shift, src * scale + src_shift, updated


class RegistrationPairs(Dataset):
    """Load scan pairs and ground-truth poses from one metadata split."""

    def __init__(self, root, subset, cfg, limit=None):
        """Read the named subset under root/metadata, optionally retaining only its
        first limit rows.
        """
        self.root = root
        self.training = subset == "train"
        self.cfg = cfg
        self.path = root / "metadata" / (subset + ".pkl")
        with self.path.open("rb") as stream:
            rows = pickle.load(stream)
        self.total = len(rows)
        self.rows = rows[:limit]
        if not self.rows:
            raise ValueError(f"No registration pairs in {self.path}")

    def load_points(self, name):
        """Load a scan relative to the dataset root and randomly subsample it if it
        exceeds the split's point limit.
        """
        points = np.load(self.root / name)
        limit = (
            self.cfg.train.point_limit if self.training else self.cfg.test.point_limit
        )
        if limit is not None and len(points) > limit:
            points = points[np.random.permutation(len(points))[:limit]]
        return points

    def __getitem__(self, index):
        """Return reference/source XYZ and a 4-by-4 pose as float32 arrays.

        Training pairs receive random augmentation.
        """
        row = self.rows[index]
        ref, src = self.load_points(row["pcd0"]), self.load_points(row["pcd1"])
        transform = row["transform"]
        if self.training and self.cfg.train.use_augmentation:
            ref, src, transform = augment_pair(ref, src, transform, self.cfg.train)
        return {
            "ref_points": ref.astype(np.float32),
            "src_points": src.astype(np.float32),
            "transform": transform.astype(np.float32),
        }

    def __len__(self):
        """Return the number of pairs retained after applying the dataset limit."""
        return len(self.rows)


def make_loader(dataset, cfg, workers, validation=False):
    """Build a single-pair loader using the configured pyramid, shuffling training pairs
    and applying the training coarse-point cap during validation.
    """
    # The nuScenes training recipe caps the coarsest layer on train and val only.
    coarse_limit = (
        cfg.train.max_coarse_points if dataset.training or validation else None
    )
    return build_dataloader_stack_mode(
        dataset,
        registration_collate_fn_stack_mode,
        cfg.backbone.num_stages,
        cfg.backbone.init_voxel_size,
        cfg.backbone.num_neighbors,
        cfg.backbone.subsample_ratio,
        batch_size=1,
        num_workers=workers,
        shuffle=dataset.training,
        max_points=coarse_limit,
    )
