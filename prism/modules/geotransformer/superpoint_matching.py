import torch
import torch.nn as nn

from prism.modules.ops import pairwise_distance


class SuperPointMatching(nn.Module):
    """Return the strongest coarse correspondences between valid superpoints."""

    def __init__(self, num_correspondences, dual_normalization=True):
        """Set the maximum number of matches and whether to normalize descriptor scores
        in both directions.
        """
        super().__init__()
        self.num_correspondences = num_correspondences
        self.dual_normalization = dual_normalization

    def forward(self, ref_feats, src_feats, ref_masks, src_masks):
        """Return reference indices, source indices and scores for the strongest
        positive matches between unmasked superpoints.
        """
        ref_indices = ref_masks.nonzero(as_tuple=True)[0]
        src_indices = src_masks.nonzero(as_tuple=True)[0]
        distances = pairwise_distance(ref_feats[ref_indices], src_feats[src_indices], normalized=True)
        scores = torch.exp(-distances)
        if self.dual_normalization:
            scores = (scores / scores.sum(dim=1, keepdim=True)) * (scores / scores.sum(dim=0, keepdim=True))
        count = min(self.num_correspondences, scores.numel())
        corr_scores, corr_indices = scores.reshape(-1).topk(count)
        valid = corr_scores > 0
        corr_indices = corr_indices[valid]
        return ref_indices[corr_indices // scores.shape[1]], src_indices[corr_indices % scores.shape[1]], corr_scores[valid]
