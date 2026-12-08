import torch
import torch.nn as nn
import torch.nn.functional as F


class PointDualMatching(nn.Module):
    """Score point correspondences inside matched patches by normalizing similarities in
    both directions.
    """

    def __init__(self, dim):
        """Build the shared linear projection for descriptors of width dim."""
        super().__init__()
        self.proj1 = nn.Linear(dim, dim, True)

    def forward(self, ref_node_corr_knn_feats, src_node_corr_knn_feats, ref_node_corr_knn_scores, src_node_corr_knn_scores, ref_node_corr_knn_masks, src_node_corr_knn_masks):
        """Score valid point pairs within each matched patch.
        Args:
            ref_node_corr_knn_feats: torch.Tensor (N, k, D)
            src_node_corr_knn_feats: torch.Tensor (N, k, D)
            ref_node_corr_knn_scores: torch.Tensor (N, k)
            src_node_corr_knn_scores: torch.Tensor (N, k)
            ref_node_corr_knn_masks: torch.bool (N, k)
            src_node_corr_knn_masks: torch.bool (N, k)

        Returns:
            matching_scores: torch.Tensor (N, k, k)
        """
        m_ref_feats, m_src_feats = self.proj1(ref_node_corr_knn_feats), self.proj1(src_node_corr_knn_feats)

        scores = torch.einsum('bnd,bmd->bnm', m_ref_feats, m_src_feats)  # (P, K, K)
        scores = scores / m_ref_feats.shape[-1] ** 0.5

        batch_size, num_row, num_col = scores.shape
        # Exclude padded source columns before normalizing each reference row.
        padded_row_masks = scores.new_zeros((batch_size, num_row, num_col))
        padded_row_masks.masked_fill_(~src_node_corr_knn_masks[:, None, :], float('-inf'))

        # Exclude padded reference rows before normalizing each source column.
        padded_col_masks = scores.new_zeros((batch_size, num_row, num_col))
        padded_col_masks.masked_fill_(~ref_node_corr_knn_masks[:, :, None], float('-inf'))
        # A match must score well in both directions and both points must be matchable.
        matching_scores = F.softmax(scores + padded_row_masks, -1) * F.softmax(scores + padded_col_masks, 1)
        matching_scores = matching_scores * ref_node_corr_knn_scores[:, :, None] * src_node_corr_knn_scores[:, None, :]
        return matching_scores
