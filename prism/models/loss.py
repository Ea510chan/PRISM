import torch
import torch.nn as nn
from prism.modules.loss import WeightedCircleLoss
from prism.modules.ops.transformation import apply_transform
from prism.modules.ops.pairwise_distance import pairwise_distance
from prism.modules.prompt.prompt_queried_aggregation import prompt_agreement_weights


class SuperpointMatchingLoss(nn.Module):
    """Train coarse descriptors with an overlap-weighted circle loss."""

    def __init__(self, cfg):
        """Load the descriptor margins and positive-overlap cutoff from cfg.coarse_loss.
        """
        super().__init__()
        self.weighted_circle_loss = WeightedCircleLoss(
            cfg.coarse_loss.positive_margin,
            cfg.coarse_loss.negative_margin,
            cfg.coarse_loss.positive_optimal,
            cfg.coarse_loss.negative_optimal,
            cfg.coarse_loss.log_scale,
        )
        self.positive_overlap = cfg.coarse_loss.positive_overlap

    def forward(self, output_dict):
        """Return the coarse descriptor loss using ground-truth overlaps to weight
        positive pairs and zero overlap to identify negatives.
        """
        ref_feats = output_dict["ref_feats_c"]
        src_feats = output_dict["src_feats_c"]
        gt_node_corr_indices = output_dict["gt_node_corr_indices"]
        gt_node_corr_overlaps = output_dict["gt_node_corr_overlaps"]
        gt_ref_node_corr_indices = gt_node_corr_indices[:, 0]
        gt_src_node_corr_indices = gt_node_corr_indices[:, 1]

        feat_dists = torch.sqrt(
            pairwise_distance(ref_feats, src_feats, normalized=True)
        )

        overlaps = torch.zeros_like(feat_dists)
        overlaps[gt_ref_node_corr_indices, gt_src_node_corr_indices] = (
            gt_node_corr_overlaps
        )
        pos_masks = torch.gt(overlaps, self.positive_overlap)
        neg_masks = torch.eq(overlaps, 0)
        pos_scales = torch.sqrt(overlaps * pos_masks.float())

        loss = self.weighted_circle_loss(pos_masks, neg_masks, feat_dists, pos_scales)

        return loss


class FineMatchingLoss(nn.Module):  # for fine dual matching
    """Supervise fine point matches and rotation-equivariant vectors within
    corresponding patches.
    """

    def __init__(self, cfg):
        """Read the geometric labeling radii and feature contrastive margins from
        cfg.fine_loss.
        """
        super().__init__()
        self.positive_radius = cfg.fine_loss.positive_radius
        self.negative_radius = cfg.fine_loss.negative_radius
        self.positive_margin = cfg.fine_loss.positive_margin
        self.negative_margin = cfg.fine_loss.negative_margin

    def forward(self, output_dict, data_dict):
        """Return the invariant matching loss and equivariant contrastive loss.

        Transform source points into the reference frame to label valid neighbor pairs.
        Unmatched valid points supervise the matchability scores.
        """
        ref_node_corr_knn_points = output_dict["ref_node_corr_knn_points"]
        src_node_corr_knn_points = output_dict["src_node_corr_knn_points"]
        ref_node_corr_knn_masks = output_dict["ref_node_corr_knn_masks"]
        src_node_corr_knn_masks = output_dict["src_node_corr_knn_masks"]
        ref_node_corr_knn_scores = output_dict["ref_node_corr_knn_scores"]
        src_node_corr_knn_scores = output_dict["src_node_corr_knn_scores"]

        matching_scores = output_dict["matching_scores"]
        transform = data_dict["transform"]
        src_node_corr_knn_points = apply_transform(src_node_corr_knn_points, transform)
        dists = pairwise_distance(
            ref_node_corr_knn_points, src_node_corr_knn_points
        )  # (B, N, M)
        gt_masks = torch.logical_and(
            ref_node_corr_knn_masks.unsqueeze(2), src_node_corr_knn_masks.unsqueeze(1)
        )
        gt_corr_map = torch.lt(dists, self.positive_radius**2)
        gt_corr_map = torch.logical_and(gt_corr_map, gt_masks)
        # Valid points without any true partner supervise the unmatched probability.
        slack_row_labels = torch.logical_and(
            torch.eq(gt_corr_map.sum(2), 0), ref_node_corr_knn_masks
        )
        slack_col_labels = torch.logical_and(
            torch.eq(gt_corr_map.sum(1), 0), src_node_corr_knn_masks
        )

        fine_ri_loss = -(
            matching_scores[gt_corr_map].log().mean()
            + 0.5 * (1 - ref_node_corr_knn_scores)[slack_row_labels].log().mean()
            + 0.5 * (1 - src_node_corr_knn_scores)[slack_col_labels].log().mean()
        )

        neg_map = torch.gt(dists, self.negative_radius**2)
        neg_map = torch.logical_and(neg_map, gt_masks)
        fine_re_loss = self.fine_rotation_contrastive_loss(output_dict, gt_corr_map, neg_map, transform)

        return fine_ri_loss, fine_re_loss

    def fine_rotation_contrastive_loss(self, out_dict, gt_corr_map, neg_map, gt_trans):
        """Contrast source and reference vector features after applying the ground-truth
        rotation.

        Return zero when gt_corr_map contains no positives.
        """
        ref_feats = out_dict["re_ref_node_corr_knn_feats"]
        src_feats = out_dict["re_src_node_corr_knn_feats"]
        batch_indices, ref_indices, src_indices = torch.nonzero(
            gt_corr_map, as_tuple=True
        )
        if batch_indices.shape[0] == 0:
            return torch.tensor(0.0, device=ref_feats.device)
        ref_feats_rot = ref_feats[batch_indices, ref_indices]
        src_feats_rot = src_feats[batch_indices, src_indices]
        src_feats_rot = torch.einsum("bck, lk -> bcl", src_feats_rot, gt_trans[:3, :3])
        pos_loss = torch.relu(
            torch.norm(src_feats_rot - ref_feats_rot, 2, -1) - self.positive_margin
        ).mean()

        batch_indices, ref_indices, src_indices = torch.nonzero(neg_map, as_tuple=True)
        ref_feats_rot = ref_feats[batch_indices, ref_indices]
        src_feats_rot = src_feats[batch_indices, src_indices]
        src_feats_rot = torch.einsum("bck, lk -> bcl", src_feats_rot, gt_trans[:3, :3])
        neg_loss = torch.relu(
            self.negative_margin - torch.norm(src_feats_rot - ref_feats_rot, 2, -1)
        ).mean()
        re_loss = pos_loss + neg_loss
        return re_loss


class PatchEquivarianceLoss(nn.Module):
    """Patch rotation contrastive and patch anchor equivariance losses (Eqs. 16–17)."""

    def __init__(self, cfg):
        """Read patch overlap thresholds and feature distance margins from
        cfg.node_re_loss.
        """
        super().__init__()
        self.positive_margin = cfg.node_re_loss.positive_margin
        self.negative_margin = cfg.node_re_loss.negative_margin
        self.positive_overlap = cfg.node_re_loss.positive_overlap
        self.negative_overlap = cfg.node_re_loss.negative_overlap

    def patch_anchor_equivariance_loss(self, src_re_pts_n, ref_re_pts_n, gt_trans, weights):
        """L_pa: align corresponding prompt-queried anchors under the GT pose."""
        src_pts_rot = (
            torch.einsum("nbk, lk -> nbl", src_re_pts_n, gt_trans[:3, :3])
            + gt_trans[:3, 3][None, None, ...]
        )
        return (
            torch.relu(
                torch.norm(src_pts_rot - ref_re_pts_n, 2, -1) - self.positive_margin
            )
            * weights
        ).mean()

    def forward(self, output_dict, data_dict):
        """Return the patch contrastive and anchor alignment losses plus the available
        query regularizer.

        Use node overlaps to select positive and negative patch pairs. The ground-truth
        transform aligns the source vectors and anchors to the reference frame. Return
        zero if no positive pair meets the overlap threshold.
        """

        gt_trans = data_dict["transform"]  # [4, 4]
        src_re_inv_feats_node = output_dict["re_src_inv_feats_n"]
        ref_re_inv_feats_node = output_dict["re_ref_inv_feats_n"]
        src_re_feats_node = output_dict["re_src_feats_n"]
        ref_re_feats_node = output_dict["re_ref_feats_n"]
        node_overlap_ratios = output_dict["node_overlap_ratios"]

        src_re_pts_n = output_dict["src_re_pts_n"]
        ref_re_pts_n = output_dict["ref_re_pts_n"]

        # High-overlap pairs supervise rotated features and transformed anchors.
        # Low-overlap pairs supply negatives for the feature margin. Rows of
        # node_overlap_ratios index source patches and columns reference patches.
        pos_corr_mask = torch.gt(node_overlap_ratios, self.positive_overlap)
        neg_corr_mask = torch.lt(node_overlap_ratios, self.negative_overlap)

        src_indices, ref_indices = torch.nonzero(pos_corr_mask, as_tuple=True)
        num_pos_corr = ref_indices.shape[0]
        if num_pos_corr == 0:
            return torch.tensor(0.0, device=ref_re_feats_node.device)
        ref_feats_rot = ref_re_feats_node[ref_indices]
        src_feats_rot = src_re_feats_node[src_indices]
        ref_ri_feats = ref_re_inv_feats_node[ref_indices]
        src_ri_feats = src_re_inv_feats_node[src_indices]
        # The loss module stays in training mode, so this dropout also applies during
        # validation.
        weights = prompt_agreement_weights(
            ref_ri_feats, src_ri_feats, dropout=0.3, training=self.training
        )  # (num_corr, num_prompt)
        src_feats_rot = torch.einsum(
            "nbck, lk -> nbcl", src_feats_rot, gt_trans[:3, :3]
        )
        pos_loss = (
            torch.relu(
                torch.norm(src_feats_rot - ref_feats_rot, 2, -1) - self.positive_margin
            )
            * weights.unsqueeze(-1)
        ).mean()

        src_re_pts_n = src_re_pts_n[src_indices]  # num_valid_corr, num_prompt, 3
        ref_re_pts_n = ref_re_pts_n[ref_indices]
        anchor_loss = self.patch_anchor_equivariance_loss(src_re_pts_n, ref_re_pts_n, gt_trans, weights)

        src_indices, ref_indices = torch.nonzero(neg_corr_mask, as_tuple=True)
        num_neg_corr = ref_indices.shape[0]
        # Cap negative pairs at the positive count so they do not dominate sampling.
        num_neg_corr_retain = min(num_neg_corr, num_pos_corr)
        if num_neg_corr_retain < num_neg_corr:
            sampled_indices = torch.randperm(num_neg_corr)[:num_neg_corr_retain]
            ref_indices = ref_indices[sampled_indices]
            src_indices = src_indices[sampled_indices]
        ref_feats_rot = ref_re_feats_node[ref_indices]
        src_feats_rot = src_re_feats_node[src_indices]
        src_feats_rot = torch.einsum(
            "nbck, lk -> nbcl", src_feats_rot, gt_trans[:3, :3]
        )
        neg_loss = torch.relu(
            self.negative_margin - torch.norm(src_feats_rot - ref_feats_rot, 2, -1)
        ).mean()
        patch_rotation_contrastive_loss = pos_loss + neg_loss

        return (
            patch_rotation_contrastive_loss
            + anchor_loss
            + output_dict["patch_re_queries_orthogonal_loss"]
        )


class RegistrationLoss(nn.Module):
    """Combine the coarse, fine and patch registration losses."""

    def __init__(self, cfg):
        """Build the coarse, fine and patch objectives and read their weights from
        cfg.loss.
        """
        super().__init__()
        self.weights = cfg.loss
        self.coarse = SuperpointMatchingLoss(cfg)
        self.fine = FineMatchingLoss(cfg)
        self.patch = PatchEquivarianceLoss(cfg)

    def forward(self, output, pair):
        """Return the weighted scalar training objective and its weighted terms.

        The objective is zero, so no update follows, when it is not finite or when the
        fine matching scores contain NaN.
        """
        ri, re = self.fine(output, pair)
        terms = {
            "coarse_loss": self.weights.weight_coarse_loss * self.coarse(output),
            "f_ri_loss": self.weights.weight_fine_ri_loss * ri,
            "f_re_loss": self.weights.weight_fine_re_loss * re,
            "n_re_loss": self.weights.weight_node_re_loss * self.patch(output, pair),
        }
        total = sum(terms.values())
        if not torch.isfinite(total) or torch.isnan(output["matching_scores"]).any():
            total = total.new_zeros(())
        return total, terms
