# ----------------------------------------------------------------------------
# Copyright (c) 2024 Amar Ali-bey
#
# https://github.com/amaralibey/Bag-of-Queries
#
# See LICENSE file in the project root.
# ----------------------------------------------------------------------------

import torch
from torch import nn
from torch.nn import functional as F
import math


class PromptQueriedAggregation(nn.Module):
    """Pool invariant features, equivariant vectors and XYZ within each patch using
    learned attention queries.
    """

    def __init__(self, invariant_feat_dim, covariant_feat_dim, num_queries, nheads=4):
        """Initialize the prompt bank and its self-attention heads."""
        super().__init__()
        self.invariant_feat_dim = invariant_feat_dim
        self.covariant_feat_dim = covariant_feat_dim
        self.num_queries = num_queries
        self.query = nn.Parameter(torch.randn(num_queries, invariant_feat_dim))
        torch.nn.init.orthogonal_(self.query)

        # Self-attention lets the learned prompts exchange information.
        self.self_attn = torch.nn.MultiheadAttention(invariant_feat_dim, num_heads=nheads, batch_first=True)
        self.norm_q = torch.nn.LayerNorm(invariant_feat_dim)

        self.norm_inv = torch.nn.LayerNorm(invariant_feat_dim)

    def query_diverse(self):
        """Penalize similarity between attended queries and deviations of the learned
        query norms from one.
        """
        query = self.query.unsqueeze(0)
        query = self.self_attn(query, query, query)[0][0] # (B, num_queries, invariant_feat_dim)
        query = self.norm_q(query)
        # Penalize cosine similarity between different queries (off-diagonal entries).
        q = F.normalize(query, dim=1)  # (num_queries, invariant_feat_dim)
        sim = torch.matmul(q, q.T)  # (num_queries, num_queries)
        off_diag_sim = sim - torch.eye(sim.size(0), device=sim.device)
        diversity_loss = off_diag_sim.pow(2).mean()

        norm_loss = (1.0 - self.query.norm(dim=1)).pow(2).sum()

        return diversity_loss + norm_loss

    def forward(self, invariant_feat, covariant_feat, pts, matchability_scores=None, valid_mask=None):
        """Aggregate point descriptors and anchors with shared prompt-to-point weights.

        Inputs contain invariant descriptors (B, K, D), vectors (B, K, C, 3) and
        coordinates (B, K, 3). Optional matchability scores and validity masks scale the
        descriptors before attention.

        Return pooled vectors (B, Q, C, 3), invariant features (B, Q, D) and anchors
        (B, Q, 3).
        """
        B = covariant_feat.shape[0]

        if self.training:
            dropout_mask = F.dropout(torch.ones(self.num_queries, 1, device=self.query.device), p=0.3, training=True)
            active_query = self.query * dropout_mask  # (num_queries, dim)
        else:
            active_query = self.query

        query = active_query.unsqueeze(0).repeat(B,1,1)

        query = self.self_attn(query, query, query)[0] # (B, num_queries, invariant_feat_dim)
        query = self.norm_q(query)

        if matchability_scores is not None:
            invariant_feat = invariant_feat*matchability_scores.unsqueeze(-1)
            covariant_feat = covariant_feat*matchability_scores.unsqueeze(-1).unsqueeze(-1)
        if valid_mask is not None:
            invariant_feat = invariant_feat*valid_mask.unsqueeze(-1)
            covariant_feat = covariant_feat*valid_mask.unsqueeze(-1).unsqueeze(-1)

        # Derive weights from invariant features so the same weights can pool
        # vectors and coordinates in the input frame.
        attn = scaled_dot_product_attention(query=query, key=invariant_feat, training_mode=self.training, scale=10)
        out = torch.einsum('bin,bnjk->bijk', attn, covariant_feat)
        out_invariant = torch.einsum('bin,bnj->bij', attn, invariant_feat)
        out_invariant = self.norm_inv(out_invariant)
        pts = torch.einsum('bin,bnj->bij', attn, pts)
        return out, out_invariant, pts


def prompt_agreement_weights(ref_feats, src_feats, dropout=0.0, training=False):
    """Weight the prompts of each patch pair by the agreement of their invariant
    descriptors.

    Both inputs have shape (P, Q, D). Return (P, Q) weights that sum to one over the Q
    prompts. Dropout on the agreement scores applies only when training is True.
    """
    agreement = (ref_feats * src_feats).sum(dim=-1)
    agreement = F.dropout(agreement, p=dropout, training=training)
    return torch.softmax(agreement, dim=-1)


def scaled_dot_product_attention(query, key, training_mode=False, dropout_p=0.3, scale=None) -> torch.Tensor:
    """Return softmax weights over keys for each query.

    Scale query-key products and apply dropout to the logits during training. The
    caller uses the resulting weights to pool features or coordinates.
    """
    scale_factor = 1 / math.sqrt(query.size(-1)) if scale is None else scale
    attn_weight = query @ key.transpose(-2, -1) * scale_factor
    attn_weight = torch.dropout(attn_weight, dropout_p, train=training_mode)
    return torch.softmax(attn_weight, dim=-1)
