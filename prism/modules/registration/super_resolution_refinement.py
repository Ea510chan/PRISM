import numpy as np
import open3d as o3d
import torch
import torch.nn as nn
from pytorch3d.ops import knn_points, knn_gather
from torch.nn import functional as F

from prism.modules.ops import apply_transform
from prism.modules.registration.procrustes import WeightedProcrustes, score_pose_inliers
from prism.utils.feature_interpolation import interpolate_original_point_features


class FeatureGuidedPointInterpolation(nn.Module):
    """Interpolate reference matches for aligned source points using nearby coordinates
    and feature affinity.
    """

    def __init__(self, d_embed, num_neighbors, max_distance):
        """Set the neighborhood size, the distance scale and a fixed feature metric."""
        super().__init__()
        self.k = num_neighbors
        self.max_dist = max_distance
        self.W = torch.nn.Parameter(torch.eye(d_embed) * 0.5, requires_grad=False)

    def forward(self, ref_points:torch.Tensor, src_points:torch.Tensor, ref_feats:torch.Tensor, src_feats:torch.Tensor):
        """Return one interpolated reference XYZ and confidence per aligned source
        point.

        Use spatial neighbors in the reference frame and pool their positions using
        descriptor attention.
        """
        dist, knn_indices, knn_xyz = knn_points(src_points.unsqueeze(0), ref_points.unsqueeze(0), K=self.k, return_nn=True)
        weight = torch.relu(1. - dist.squeeze() / self.max_dist)  # (N, K)

        W_triu = torch.triu(self.W)
        W_symmetrical = W_triu + W_triu.T
        knn_feats = knn_gather(ref_feats.unsqueeze(0), knn_indices).squeeze(0)  # (N, K, C)
        attention_scores = torch.einsum('nc,cd,nkd->nk', src_feats, W_symmetrical, knn_feats)  # (N, K)
        attention_scores = torch.softmax(attention_scores * weight, dim=-1)  # (N, K)

        corres = torch.einsum('nk,nkc->nc', attention_scores, knn_xyz.squeeze())  # (N, 3)
        dist = torch.norm(src_points - corres, dim=-1)
        weight = torch.relu(1. - dist / self.max_dist)
        return corres, weight


class SuperResolutionRefinement(nn.Module):
    """Refine a source-to-reference pose using interpolated fine matches and, during
    inference, original-resolution ICP.
    """

    def __init__(self, input_dim, num_neighbors, acceptance_radius, original_point_radius, voxel_size, icp_radii):
        """Configure fine feature interpolation, the original-resolution search radius
        and the ICP radius schedule.
        """
        super().__init__()

        self.acceptance_radius = original_point_radius
        self.init_voxel_size = voxel_size
        self.icp_acceptance_list = icp_radii
        self.matching_radius = acceptance_radius
        self.fine_matching = FeatureGuidedPointInterpolation(input_dim, num_neighbors, acceptance_radius)
        self.procrustes = WeightedProcrustes()

    def forward(self, features, estimated_transform, verification_set):
        """Section 3.5: refine the pose at fine and original point resolutions."""
        delta = self.interpolate_fine_grained_points(
            verification_set, features["src_points_f"], features["ref_points_f"],
            features["src_feats_f"], features["ref_feats_f"], estimated_transform,
        )
        estimated_transform = delta @ estimated_transform
        if not self.training:
            with torch.no_grad():
                estimated_transform = self.align_original_resolution_points(
                    features["src_points"], features["ref_points"],
                    features["src_points_f"], features["ref_points_f"],
                    features["src_feats_f"], features["ref_feats_f"],
                    estimated_transform,
                )
        return estimated_transform

    def interpolate_fine_grained_points(self, verification_set, src_points_f, ref_points_f, src_feats_f, ref_feats_f, transform):
        """Fit a 4-by-4 pose correction in the reference frame.

        Combine the verification set (source points, reference points, scores) with
        matches interpolated for transformed fine points. Left-multiply the current pose
        by this correction.
        """
        src_corr_points, ref_corr_points, corr_scores = verification_set
        src_corr_points_tform = apply_transform(src_corr_points, transform)
        dist = torch.norm(src_corr_points_tform - ref_corr_points, dim=-1)
        cur_corr_scores = corr_scores * torch.lt(dist, self.matching_radius).float()

        src_xyz_f = apply_transform(src_points_f, transform)
        ref_xyz_f, weight = self.fine_matching(ref_points_f, src_xyz_f, ref_feats_f, src_feats_f)

        src_corres_xyz = torch.cat([src_corr_points_tform, src_xyz_f], dim=0)
        ref_corres_xyz = torch.cat([ref_corr_points, ref_xyz_f], dim=0)
        corr_weight = torch.cat([cur_corr_scores, weight], dim=0)

        return self.procrustes(src_corres_xyz, ref_corres_xyz, corr_weight)

    def align_original_resolution_points(self, src_points, ref_points, src_points_f, ref_points_f, src_feats_f, ref_feats_f, estimated_transform):
        """Interpolate features at selected original points, then refine the pose by ICP."""

        # Limit feature interpolation to original points near the aligned overlap.
        dis_mask = torch.cdist(apply_transform(src_points, estimated_transform), ref_points) < self.acceptance_radius
        src_o2o_index = dis_mask.sum(1)>0
        src_points_o2o_corr = src_points[src_o2o_index]
        if len(src_points_o2o_corr) == 0:
            return estimated_transform
        dis_mask = dis_mask[src_o2o_index,:]
        src_feats_o2o_corr, invalid_src_mask = interpolate_original_point_features(src_points_o2o_corr, src_points_f, src_feats_f, 8, 3*self.init_voxel_size)
        src_points_o2o_corr = src_points_o2o_corr[~invalid_src_mask]  # filter invalid points
        src_feats_o2o_corr = src_feats_o2o_corr[~invalid_src_mask]  # filter invalid features
        dis_mask = dis_mask[~invalid_src_mask,:]  # filter invalid features
        ref_o2o_index = dis_mask.sum(0)>0
        ref_points_o2o_corr = ref_points[ref_o2o_index]
        ref_feats_o2o_corr, invalid_ref_mask = interpolate_original_point_features(ref_points_o2o_corr, ref_points_f, ref_feats_f, 8, 3*self.init_voxel_size)
        dis_mask = dis_mask[:, ref_o2o_index]
        ref_points_o2o_corr = ref_points_o2o_corr[~invalid_ref_mask]  # filter invalid points
        ref_feats_o2o_corr = ref_feats_o2o_corr[~invalid_ref_mask]  # filter invalid features
        dis_mask = dis_mask[:, ~invalid_ref_mask]

        src_corr_points = src_points_o2o_corr
        src_corr_feats = src_feats_o2o_corr

        sim_mat = torch.einsum('md, nd-> mn', src_corr_feats, ref_feats_o2o_corr)*dis_mask.float()

        # Select one reference partner per source point for the initial ICP pass.
        sim_mat = F.softmax(sim_mat, dim=1)
        ref_indices = torch.argmax(sim_mat, dim=1)
        ref_corr_points = ref_points_o2o_corr[ref_indices]
        corr_scores = sim_mat[torch.arange(sim_mat.shape[0]), ref_indices]

        # Start ICP on all selected pairs, then filter by the current pose at each later radius.
        for step in range(len(self.icp_acceptance_list)):
            acceptance_radius = self.icp_acceptance_list[step]
            if step > 0:
                cur_corr_scores = score_pose_inliers(
                    ref_corr_points, src_corr_points, corr_scores, estimated_transform, acceptance_radius
                )
                # Use ICP for refinement if we have enough correspondences
                valid_corr_idx = cur_corr_scores > 0.0
                src_corr_points_filtered = src_corr_points[valid_corr_idx]
                ref_corr_points_filtered = ref_corr_points[valid_corr_idx]
                flag = valid_corr_idx.sum() > 10
            else:
                src_corr_points_filtered = src_corr_points
                ref_corr_points_filtered = ref_corr_points
                flag = True

            if flag:
                pcd0 = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(src_corr_points_filtered.cpu().numpy()))
                pcd1 = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(ref_corr_points_filtered.cpu().numpy()))
                reg = o3d.pipelines.registration.registration_icp(
                    pcd0, pcd1, acceptance_radius, estimated_transform.cpu().numpy(),
                    o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=200))
                if len(np.asarray(reg.correspondence_set)) > 10:
                    estimated_transform = torch.from_numpy(reg.transformation.copy()).float().to(estimated_transform.device)

        return estimated_transform
