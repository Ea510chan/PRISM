from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from prism.modules.ops import apply_transform
from prism.modules.prompt.prompt_queried_aggregation import prompt_agreement_weights
from prism.modules.registration.procrustes import WeightedProcrustes, solve_local_rotations, score_pose_inliers


class MultiScaleHypothesisProposer(nn.Module):
    """Generate global, patch and fine-point rigid poses and verify them against dense
    correspondences.
    """

    def __init__(self, k, acceptance_radius, confidence_threshold):
        """Set the top-k vote count, confidence cutoff for voters and geometric inlier
        radius.
        """
        super().__init__()
        self.k = k
        self.acceptance_radius = acceptance_radius
        self.confidence_threshold = confidence_threshold
        self.procrustes = WeightedProcrustes()

    def propose_global_hypothesis(self, src_anchors, ref_anchors, anchor_inlier_scores):
        """MHP-G: estimate one global pose from confidence-weighted patch anchors."""
        return self.procrustes(src_anchors, ref_anchors, anchor_inlier_scores)

    def compute_correspondence_matrix(self, score_mat, ref_knn_masks, src_knn_masks):
        """Return two boolean masks: one top match per patch for pose proposals and
        confident per-source top-k matches for voting.
        """
        mask_mat = torch.logical_and(ref_knn_masks.unsqueeze(2), src_knn_masks.unsqueeze(1))

        batch_size, _, src_length = score_mat.shape
        device = score_mat.device
        batch_indices = torch.arange(batch_size, device=device)

        # correspondences from source side
        src_topk_scores, src_topk_indices = score_mat.topk(k=self.k, dim=1)  # (B, K, N)
        src_batch_indices = batch_indices.view(batch_size, 1, 1).expand(-1, self.k, src_length)  # (B, K, N)
        src_indices = torch.arange(src_length, device=device).view(1, 1, src_length).expand(batch_size, self.k, -1)  # (B, K, N)
        src_score_mat = torch.zeros_like(score_mat)
        src_score_mat[src_batch_indices, src_topk_indices, src_indices] = src_topk_scores
        # correspondences used to vote for hypotheses
        voter_corr_mat = src_score_mat > self.confidence_threshold

        # top-1 hypotheses used to generate hypotheses for each node
        num_node = mask_mat.shape[0]
        corr_scores, corr_indices = score_mat.reshape(num_node, -1).topk(k=1, largest=True)
        ref_batch_indices = batch_indices.view(batch_size, 1)  # (B, 1)
        ref_sel_indices = corr_indices // score_mat.shape[2]
        src_sel_indices = corr_indices % score_mat.shape[2]
        corr_mat = torch.zeros_like(mask_mat)
        corr_mat[ref_batch_indices, ref_sel_indices, src_sel_indices] = True

        corr_mat = torch.logical_and(corr_mat, mask_mat)
        voter_corr_mat = torch.logical_and(voter_corr_mat, mask_mat)
        return corr_mat, voter_corr_mat

    def propose_superpoint_patch_hypotheses(
        self, ri_ref_feats_n, ri_src_feats_n, re_ref_feats_n, re_src_feats_n,
        ref_corr_points, src_corr_points,
    ):
        """Return one 4-by-4 source-to-reference pose per patch pair.

        Fit rotations to equivariant vectors and translations to the prompt-weighted
        anchor offsets.
        """
        weights = prompt_agreement_weights(ri_ref_feats_n, ri_src_feats_n)

        weights_expand = weights[:,:,None].expand_as(re_ref_feats_n[...,0]).reshape(re_ref_feats_n.shape[0],-1)
        re_ref_feats_n = re_ref_feats_n.reshape(re_ref_feats_n.shape[0],-1,3)
        re_src_feats_n = re_src_feats_n.reshape(re_src_feats_n.shape[0],-1,3)
        point_rotations = solve_local_rotations(re_src_feats_n, re_ref_feats_n, weights_expand) # B 3 3

        # Translate the rotated source anchors onto their weighted reference center.
        aligned_src_points = torch.einsum('bmn, bpn->bpm', point_rotations, src_corr_points)
        t = ((ref_corr_points - aligned_src_points)*weights[:,:,None]).sum(dim=1)

        transforms = torch.eye(4, device=re_ref_feats_n.device).unsqueeze(0).repeat(t.shape[0], 1, 1)
        transforms[:, :3, :3] = point_rotations
        transforms[:, :3, 3] = t
        return transforms

    def propose_fine_point_hypotheses(self, ref_corr_feats, src_corr_feats, ref_corr_points, src_corr_points):
        """Return one source-to-reference pose per point match, aligning its vector
        channels to estimate rotation and its XYZ pair to determine translation.
        """
        point_rotations = solve_local_rotations(src_corr_feats, ref_corr_feats)  # (B, 3, 3)
        aligned_src_points = torch.einsum('bmn, bn->bm', point_rotations, src_corr_points)
        t = ref_corr_points - aligned_src_points
        transforms = torch.eye(4, device=ref_corr_feats.device).unsqueeze(0).repeat(t.shape[0], 1, 1)
        transforms[:, :3, :3] = point_rotations
        transforms[:, :3, 3] = t
        return transforms

    def propose_multi_scale_hypotheses(
        self,
        ref_knn_points,
        src_knn_points,
        re_ref_knn_feats,
        re_src_knn_feats,
        ref_knn_masks,
        src_knn_masks,
        score_mat,
        ri_ref_feats_n,
        ri_src_feats_n,
        re_ref_feats_n,
        re_src_feats_n,
        ref_re_pts_n,
        src_re_pts_n,
        global_hypothesis=None,
    ):
        """Combine the global, superpoint patch-wise and fine point-wise pose proposals."""
        corr_mat, voter_corr_mat = self.compute_correspondence_matrix(score_mat, ref_knn_masks, src_knn_masks)

        # Extract dense correspondences
        batch_indices, ref_indices, src_indices = torch.nonzero(corr_mat, as_tuple=True)
        global_ref_corr_points = ref_knn_points[batch_indices, ref_indices]
        global_src_corr_points = src_knn_points[batch_indices, src_indices]
        ref_corr_feats, src_corr_feats = re_ref_knn_feats[batch_indices, ref_indices], re_src_knn_feats[batch_indices, src_indices]

        # Each fine match supplies a rotation from its equivariant vector channels.
        transformation_hypotheses_points = self.propose_fine_point_hypotheses(
            ref_corr_feats, src_corr_feats, global_ref_corr_points, global_src_corr_points
        )

        transformation_hypotheses = self.propose_superpoint_patch_hypotheses(
            ri_ref_feats_n, ri_src_feats_n, re_ref_feats_n, re_src_feats_n, ref_re_pts_n, src_re_pts_n
        )
        if global_hypothesis is not None:
            transformation_hypotheses = torch.cat([transformation_hypotheses, global_hypothesis.unsqueeze(0)], dim=0)  # (B+1, 4, 4)
        transformation_hypotheses = torch.cat([transformation_hypotheses, transformation_hypotheses_points], dim=0)

        batch_v_indices, ref_v_indices, src_v_indices = torch.nonzero(voter_corr_mat, as_tuple=True)
        ref_corr_points = ref_knn_points[batch_v_indices, ref_v_indices]
        src_corr_points = src_knn_points[batch_v_indices, src_v_indices]
        corr_scores = score_mat[batch_v_indices, ref_v_indices, src_v_indices]

        # Keep the first score in ascending order for each unique point pair.
        sorted_indices = torch.argsort(corr_scores, descending=False)
        ref_corr_points = ref_corr_points[sorted_indices]
        src_corr_points = src_corr_points[sorted_indices]
        corr_scores = corr_scores[sorted_indices]

        cat_tensors = torch.cat([ref_corr_points, src_corr_points], dim=1)
        cat_cpu = cat_tensors.cpu().numpy()  # (N, 6)
        unique_rows, first_indices = np.unique(cat_cpu, axis=0, return_index=True)
        cat_tensors = torch.from_numpy(unique_rows).float().to(cat_tensors.device)
        first_indices = torch.from_numpy(first_indices).long().to(cat_tensors.device)
        ref_corr_points, src_corr_points = cat_tensors[:, :3], cat_tensors[:, 3:6]
        corr_scores = corr_scores[first_indices]
        torch.cuda.empty_cache()

        return ref_corr_points, src_corr_points, corr_scores, transformation_hypotheses

    def select_and_refine_hypothesis(
        self, ref_corr_points, src_corr_points, corr_scores, transformation_hypotheses,
    ):
        """Select the pose with maximum inlier ratio and refine it on the verification set."""
        # keep top-k correspondences based on the correspondence scores
        top_k_indices = self.keep_topk_per_src(src_corr_points, corr_scores, k=self.k)

        ref_corr_points = ref_corr_points[top_k_indices]
        src_corr_points = src_corr_points[top_k_indices]
        corr_scores = corr_scores[top_k_indices]

        # Calculate residuals and find inliers
        batch_aligned_src_corr_points = apply_transform(src_corr_points.unsqueeze(0), transformation_hypotheses)
        batch_corr_residuals = torch.linalg.norm(ref_corr_points.unsqueeze(0) - batch_aligned_src_corr_points, dim=2)
        batch_inlier_masks = torch.lt(batch_corr_residuals, self.acceptance_radius)  # (P, N)
        ir = batch_inlier_masks.float().mean(dim=1)
        best_index = ir.argmax()

        # Get scores of correspondences that are inliers for the best hypothesis
        cur_corr_scores = corr_scores * batch_inlier_masks[best_index].float()

        # global refinement
        estimated_transform = self.procrustes(src_corr_points, ref_corr_points, cur_corr_scores)
        for _ in range(5):
            cur_corr_scores = score_pose_inliers(
                ref_corr_points, src_corr_points, corr_scores, estimated_transform, self.acceptance_radius
            )
            estimated_transform = self.procrustes(src_corr_points, ref_corr_points, cur_corr_scores)

        verification_set = [src_corr_points, ref_corr_points, cur_corr_scores]
        return estimated_transform, verification_set

    def keep_topk_per_src(self, src_corr_points, corr_scores, k=2):
        """Return indices of the k highest-scoring matches per source XYZ after rounding
        coordinates to four decimal places.
        """
        # Round source coordinates so that float noise does not split a group.
        rounded_src = torch.round(src_corr_points * 1e4) / 1e4  # (N, 3)
        src_keys = ["{:.4f},{:.4f},{:.4f}".format(*pt.tolist()) for pt in rounded_src]

        group_indices = defaultdict(list)
        for idx, key in enumerate(src_keys):
            group_indices[key].append(idx)

        # Within each group, keep the k highest-scoring matches.
        keep_indices = []
        for indices in group_indices.values():
            group_scores = corr_scores[indices]
            topk = torch.topk(group_scores, min(k, len(indices)), largest=True).indices
            top_indices = [indices[i] for i in topk.tolist()]
            keep_indices.extend(top_indices)

        return torch.tensor(keep_indices, dtype=torch.long, device=corr_scores.device)

    def update_corr_scores_with_tform(self, verification_set, estimated_transform):
        """Return source points, reference points and new scores that fall linearly to
        zero at the acceptance radius.
        """
        src_corr_points, ref_corr_points, corr_scores = verification_set

        src_corr_points_tform = apply_transform(src_corr_points, estimated_transform)
        dist = torch.norm(src_corr_points_tform - ref_corr_points, dim=-1)
        corr_scores = torch.relu(1.0 - dist / self.acceptance_radius)
        verification_set = [src_corr_points, ref_corr_points, corr_scores]
        return verification_set
