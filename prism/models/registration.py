"""PRISM registration network shared by KITTI and nuScenes."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from prism.modules.ops import index_select
from prism.modules.dual_matching import PointDualMatching
from prism.modules.geotransformer import (
    GeometricTransformer,
    SuperPointMatching,
    SuperPointTargetGenerator,
)
from prism.modules.registration import (
    MultiScaleHypothesisProposer,
    SuperResolutionRefinement,
)
from prism.modules.inlier_prediction.sc2_compatibility import SC2Compatibility
from prism.modules.prompt.prompt_queried_aggregation import (
    PromptQueriedAggregation,
    prompt_agreement_weights,
)
from prism.utils import sampling_nodes
from prism.models.backbone import PAREConvFPN


def _gather_patch_values(values, neighbor_indices):
    """The last row supplies zeros for neighbors masked out during sampling."""
    padded = torch.cat([values, torch.zeros_like(values[:1])], dim=0)
    return index_select(padded, neighbor_indices, dim=0)


class PRISM(nn.Module):
    """Estimate a rigid source-to-reference pose from a pair of point clouds.

    The network matches superpoints and their local patches, estimates poses from
    several correspondence scales, then refines the selected pose.
    """

    def __init__(self, cfg):
        """Build the backbone, matching heads, hypothesis proposer and refinement
        modules from a dataset configuration.
        """
        super().__init__()
        # Training configs carry a training_run section. Their forward pass also returns
        # the tensors used by the training metrics and skips super-resolution refinement.
        self.training_recipe = "training_run" in cfg
        self.matching_radius = cfg.model.ground_truth_matching_radius

        self.num_points_in_node = cfg.model.num_points_in_node
        self.node_radius = cfg.model.node_radius
        self.exclusive_nn_per_node = cfg.model.exclusive_nn_per_node
        self.backbone = PAREConvFPN(
            cfg.backbone.init_dim,
            cfg.backbone.output_dim,
            cfg.backbone.kernel_size,
            cfg.backbone.share_nonlinearity,
            cfg.backbone.conv_way,
            cfg.backbone.use_xyz,
        )

        self.transformer = GeometricTransformer(
            cfg.geotransformer.input_dim,
            cfg.geotransformer.output_dim,
            cfg.geotransformer.hidden_dim,
            cfg.geotransformer.num_heads,
            cfg.geotransformer.blocks,
            cfg.geotransformer.sigma_d,
            cfg.geotransformer.sigma_a,
            cfg.geotransformer.angle_k,
            reduction_a=cfg.geotransformer.reduction_a,
        )
        self.coarse_target = SuperPointTargetGenerator(
            cfg.coarse_matching.num_targets, cfg.coarse_matching.overlap_threshold
        )

        self.coarse_matching = SuperPointMatching(
            cfg.coarse_matching.num_correspondences,
            cfg.coarse_matching.dual_normalization,
        )

        self.mhp = MultiScaleHypothesisProposer(
            cfg.fine_matching.topk,
            cfg.fine_matching.acceptance_radius,
            confidence_threshold=cfg.fine_matching.confidence_threshold,
        )

        self.point_matching = PointDualMatching(dim=cfg.backbone.output_dim // 3 * 3)

        self.patch_re_feat_generator = PromptQueriedAggregation(
            invariant_feat_dim=cfg.patch_re_desc.input_dim,
            covariant_feat_dim=cfg.patch_re_desc.re_dim,
            num_queries=cfg.patch_re_desc.num_queries,
            nheads=cfg.patch_re_desc.num_heads,
        )

        self.node_consistency_filter = SC2Compatibility(sigma_d=cfg.consistency_filter.sigma_d)

        self.fine_matching = SuperResolutionRefinement(
            input_dim=cfg.fine_point_matching.input_dim,
            num_neighbors=cfg.fine_point_matching.num_neighbors,
            acceptance_radius=cfg.fine_point_matching.acceptance_radius,
            original_point_radius=cfg.fine_matching.acceptance_radius,
            voxel_size=cfg.backbone.init_voxel_size,
            # Training configs never refine, so they omit the ICP schedule.
            icp_radii=cfg.fine_matching.get("icp_acceptance_list", []),
        )

    @property
    def super_resolution_refinement(self):
        """Expose SRR under its paper name; the attribute fine_matching names its weights."""
        return self.fine_matching

    def aggregate_prompt_queried_patches(
        self,
        src_ri_feats_f,
        tgt_ri_feats_f,
        src_re_feats_f,
        tgt_re_feats_f,
        src_node_corr_knn_points,
        tgt_node_corr_knn_points,
        src_knn_scores,
        tgt_knn_scores,
        src_knn_masks,
        tgt_knn_masks,
    ):
        """Pool both sides of a matched patch pair with the same learned prompts.

        For each side, supply invariant descriptors (P, K, D), equivariant vectors (P,
        K, C, 3), XYZ (P, K, 3), point scores and validity masks (P, K). Here P counts
        patch pairs and K counts neighbors.

        Return six tensors grouped by feature type, source then target within each
        group: equivariant vectors (P, Q, C, 3), invariant descriptors (P, Q, D) and
        anchor coordinates (P, Q, 3). Q is the number of prompts.
        """
        src_re_feats_f, src_ri_feats_f, src_re_pts_f = self.patch_re_feat_generator(
            src_ri_feats_f,
            src_re_feats_f,
            src_node_corr_knn_points,
            src_knn_scores,
            src_knn_masks,
        )
        tgt_re_feats_f, tgt_ri_feats_f, tgt_re_pts_f = self.patch_re_feat_generator(
            tgt_ri_feats_f,
            tgt_re_feats_f,
            tgt_node_corr_knn_points,
            tgt_knn_scores,
            tgt_knn_masks,
        )
        return (
            src_re_feats_f,
            tgt_re_feats_f,
            src_ri_feats_f,
            tgt_ri_feats_f,
            src_re_pts_f,
            tgt_re_pts_f,
        )

    def forward(self, data_dict):
        """Estimate the source-to-reference pose for one stacked scan pair.

        data_dict contains point and length pyramids plus the backbone's neighbor and
        sampling indices. Training also requires the ground-truth source-to-reference
        transform for selecting patch pairs. Inference can run on the scans alone.

        The estimated_transform entry is a 4-by-4 source-to-reference matrix. The other
        entries expose intermediate features, correspondences and scores for supervision
        and refinement. Return None when no patch pair is selected.
        """
        output_dict = {}
        transform = data_dict.get("transform")

        # At each resolution, reference points precede source points in the stack.
        ref_length_c = data_dict["lengths"][-1][0].item()
        ref_length_f = data_dict["lengths"][1][0].item()
        ref_length = data_dict["lengths"][0][0].item()
        points_c = data_dict["points"][-1].detach()
        points_f = data_dict["points"][1].detach()
        points = data_dict["points"][0].detach()

        ref_points_c = points_c[:ref_length_c]
        src_points_c = points_c[ref_length_c:]
        ref_points_f = points_f[:ref_length_f]
        src_points_f = points_f[ref_length_f:]
        ref_points = points[:ref_length]
        src_points = points[ref_length:]

        output_dict["ref_points_f"] = ref_points_f
        output_dict["src_points_f"] = src_points_f
        output_dict["ref_points"] = ref_points
        output_dict["src_points"] = src_points

        # Form local patches and compute overlap labels when a pose is available.
        (
            node_overlap, src_patch_points, ref_patch_points,
            src_node_knn_indices, ref_node_knn_indices, src_node_masks, ref_node_masks,
        ) = sampling_nodes.generate_node_attributes_from_sampling(
            src_points_f.unsqueeze(0),
            ref_points_f.unsqueeze(0),
            transform.unsqueeze(0) if transform is not None else None,
            src_points_c,
            ref_points_c,
            nn_r_re=self.node_radius,
            max_nn=self.num_points_in_node,
            nn_intersection_r=self.matching_radius,
            exclusive_nn=self.exclusive_nn_per_node,
        )
        if node_overlap is not None:
            overlap = node_overlap[0].T
            gt_node_corr_indices = overlap.nonzero()
            gt_node_corr_overlaps = overlap[
                gt_node_corr_indices[:, 0], gt_node_corr_indices[:, 1]
            ]
            output_dict["gt_node_corr_indices"] = gt_node_corr_indices
            output_dict["gt_node_corr_overlaps"] = gt_node_corr_overlaps

        # Keep validity masks before redirecting missing neighbors to the padding row.
        ref_node_knn_points, src_node_knn_points = ref_patch_points[0], src_patch_points[0]
        ref_node_knn_masks = ref_node_knn_indices != -1  # (num_nodes, num_neighbors)
        src_node_knn_masks = src_node_knn_indices != -1  # (num_nodes, num_neighbors)
        ref_node_knn_indices.masked_fill_(~ref_node_knn_masks, ref_points_f.shape[0])
        src_node_knn_indices.masked_fill_(~src_node_knn_masks, src_points_f.shape[0])
        # Extract features at both scales. The transformer uses coarse geometry
        # to update each cloud’s descriptors in the context of the other cloud.
        re_feats_f, feats_f, feats_c, m_scores = self.backbone(data_dict)

        ref_feats_c = feats_c[:ref_length_c]
        src_feats_c = feats_c[ref_length_c:]

        ref_feats_f_split = feats_f[:ref_length_f]
        src_feats_f_split = feats_f[ref_length_f:]

        ref_feats_c, src_feats_c = self.transformer(
            ref_points_c.unsqueeze(0),
            src_points_c.unsqueeze(0),
            ref_feats_c.unsqueeze(0),
            src_feats_c.unsqueeze(0),
        )
        ref_feats_c, src_feats_c = ref_feats_c.squeeze(0), src_feats_c.squeeze(0)
        ref_feats_c_norm = F.normalize(ref_feats_c, p=2, dim=1)
        src_feats_c_norm = F.normalize(src_feats_c, p=2, dim=1)

        output_dict["ref_feats_c"] = ref_feats_c_norm
        output_dict["src_feats_c"] = src_feats_c_norm

        ref_feats_f = ref_feats_f_split
        src_feats_f = src_feats_f_split
        m_ref_scores = m_scores[:ref_length_f]
        m_src_scores = m_scores[ref_length_f:]
        re_ref_feats_f = re_feats_f[:ref_length_f]
        re_src_feats_f = re_feats_f[ref_length_f:]

        output_dict["ref_feats_f"] = ref_feats_f
        output_dict["src_feats_f"] = src_feats_f

        with torch.no_grad():
            # Measure predicted coarse matches even when ground truth supplies the
            # pairs used for fine-level supervision.
            ref_node_corr_indices, src_node_corr_indices, _ = self.coarse_matching(
                ref_feats_c_norm, src_feats_c_norm, ref_node_masks, src_node_masks
            )
            if self.training_recipe and node_overlap is not None:
                output_dict["predicted_patch_overlap"] = node_overlap[0][
                    src_node_corr_indices, ref_node_corr_indices
                ]
                output_dict["valid_knn_num_per_node"] = (
                    ref_node_knn_masks.sum(-1).float().mean()
                    + src_node_knn_masks.sum(-1).float().mean()
                ) / 2
            if self.training:
                ref_node_corr_indices, src_node_corr_indices, _ = self.coarse_target(
                    gt_node_corr_indices, gt_node_corr_overlaps
                )
            if self.training_recipe and node_overlap is not None:
                output_dict["ri_ref_feats_n"] = ref_feats_c_norm[ref_node_corr_indices]
                output_dict["ri_src_feats_n"] = src_feats_c_norm[src_node_corr_indices]
        if node_overlap is not None:
            output_dict["node_overlap_ratios"] = node_overlap[0][
                src_node_corr_indices, :
            ][:, ref_node_corr_indices]

        # Gather both neighborhoods for each selected pair in the same pair order.
        ref_node_corr_knn_indices = ref_node_knn_indices[
            ref_node_corr_indices
        ]  # (P, K)
        src_node_corr_knn_indices = src_node_knn_indices[
            src_node_corr_indices
        ]  # (P, K)
        ref_node_corr_knn_masks = ref_node_knn_masks[ref_node_corr_indices]  # (P, K)
        src_node_corr_knn_masks = src_node_knn_masks[src_node_corr_indices]  # (P, K)
        ref_node_corr_knn_points = ref_node_knn_points[
            ref_node_corr_indices
        ]  # (P, K, 3)
        src_node_corr_knn_points = src_node_knn_points[
            src_node_corr_indices
        ]  # (P, K, 3)

        if (
            ref_node_corr_knn_points.shape[0] == 0
            or src_node_corr_knn_points.shape[0] == 0
        ):
            return None

        ref_node_corr_knn_feats = _gather_patch_values(ref_feats_f, ref_node_corr_knn_indices)
        src_node_corr_knn_feats = _gather_patch_values(src_feats_f, src_node_corr_knn_indices)
        ref_node_corr_knn_scores = _gather_patch_values(m_ref_scores, ref_node_corr_knn_indices)
        src_node_corr_knn_scores = _gather_patch_values(m_src_scores, src_node_corr_knn_indices)

        output_dict["ref_node_corr_knn_points"] = ref_node_corr_knn_points  # (num_patch_pairs, num_neighbors, 3)
        output_dict["src_node_corr_knn_points"] = src_node_corr_knn_points
        output_dict["ref_node_corr_knn_masks"] = ref_node_corr_knn_masks
        output_dict["src_node_corr_knn_masks"] = src_node_corr_knn_masks

        re_ref_node_corr_knn_feats = _gather_patch_values(re_ref_feats_f, ref_node_corr_knn_indices)
        re_src_node_corr_knn_feats = _gather_patch_values(re_src_feats_f, src_node_corr_knn_indices)

        output_dict["re_ref_node_corr_knn_feats"] = (
            re_ref_node_corr_knn_feats  # (num_patch_pairs, num_neighbors, vector_channels, 3)
        )
        output_dict["re_src_node_corr_knn_feats"] = re_src_node_corr_knn_feats

        # Score point pairs inside each matched patch for fine-scale pose voting.
        matching_scores = self.point_matching(
            ref_node_corr_knn_feats,
            src_node_corr_knn_feats,
            ref_node_corr_knn_scores,
            src_node_corr_knn_scores,
            ref_node_corr_knn_masks,
            src_node_corr_knn_masks,
        )

        output_dict["matching_scores"] = matching_scores  # (num_patch_pairs, ref_neighbors, src_neighbors)
        output_dict["ref_node_corr_knn_scores"] = ref_node_corr_knn_scores
        output_dict["src_node_corr_knn_scores"] = src_node_corr_knn_scores

        # Pool each patch into prompt descriptors and their 3D anchor positions.
        (
            re_src_feats_n,
            re_ref_feats_n,
            src_re_inv_feats_n,
            ref_re_inv_feats_n,
            src_re_pts_n,
            ref_re_pts_n,
        ) = self.aggregate_prompt_queried_patches(
            src_node_corr_knn_feats,
            ref_node_corr_knn_feats,
            re_src_node_corr_knn_feats,
            re_ref_node_corr_knn_feats,
            src_node_corr_knn_points,
            ref_node_corr_knn_points,
            src_node_corr_knn_scores,
            ref_node_corr_knn_scores,
            src_node_corr_knn_masks,
            ref_node_corr_knn_masks,
        )
        output_dict["re_ref_feats_n"] = re_ref_feats_n
        output_dict["re_src_feats_n"] = re_src_feats_n
        output_dict["re_src_inv_feats_n"] = src_re_inv_feats_n
        output_dict["re_ref_inv_feats_n"] = ref_re_inv_feats_n
        output_dict["src_re_pts_n"] = src_re_pts_n
        output_dict["ref_re_pts_n"] = ref_re_pts_n

        # Use agreement between corresponding prompts to pool one anchor on each
        # side of a patch pair.
        weights = prompt_agreement_weights(ref_re_inv_feats_n, src_re_inv_feats_n)

        ref_agg_pts_n = (ref_re_pts_n * weights.unsqueeze(-1)).sum(
            dim=-2
        )  # (num_patch_pairs, 3)
        src_agg_pts_n = (src_re_pts_n * weights.unsqueeze(-1)).sum(
            dim=-2
        )  # [num_nodes, 3]

        # Weight anchor pairs by geometric consistency to fit a global pose.
        node_geo_scores = self.node_consistency_filter(ref_agg_pts_n, src_agg_pts_n)
        global_hypothesis = self.mhp.propose_global_hypothesis(
            src_agg_pts_n, ref_agg_pts_n, node_geo_scores
        )
        with torch.no_grad():
            (
                ref_corr_points,
                src_corr_points,
                corr_scores,
                hypotheses,
            ) = self.mhp.propose_multi_scale_hypotheses(
                ref_node_corr_knn_points,
                src_node_corr_knn_points,
                re_ref_node_corr_knn_feats,
                re_src_node_corr_knn_feats,
                ref_node_corr_knn_masks,
                src_node_corr_knn_masks,
                matching_scores,
                ref_re_inv_feats_n,
                src_re_inv_feats_n,
                re_ref_feats_n,
                re_src_feats_n,
                ref_re_pts_n,
                src_re_pts_n,
                global_hypothesis,
            )
            # Let point correspondences vote across scales, then refit the winner.
            estimated_transform, verification_set = self.mhp.select_and_refine_hypothesis(
                ref_corr_points, src_corr_points, corr_scores, hypotheses
            )
            verification_set = self.mhp.update_corr_scores_with_tform(
                verification_set, estimated_transform
            )

        if not self.training_recipe and verification_set[0].shape[0]:
            estimated_transform = self.super_resolution_refinement(
                output_dict, estimated_transform, verification_set
            )
        if self.training_recipe:
            output_dict["verification_set"] = verification_set
        output_dict["estimated_transform"] = estimated_transform
        output_dict["patch_re_queries_orthogonal_loss"] = (
            self.patch_re_feat_generator.query_diverse()
        )
        return output_dict
