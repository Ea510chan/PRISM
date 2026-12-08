"""Batched Euclidean nearest neighbours using the registration kernel."""
import torch
from torch import nn

from prism import knn_ext


class KNN(nn.Module):
    """Find the nearest reference points for each query using the batched CUDA kernel."""

    def __init__(self, k, transpose_mode=False):
        """Set the neighbor count and choose (B, N, D) inputs with transpose_mode or (B,
        D, N) otherwise.
        """
        super().__init__()
        self.k = k
        self.transpose_mode = transpose_mode

    @torch.no_grad()
    def forward(self, ref, query):
        """Return Euclidean distances and zero-based reference indices.

        Both outputs have shape (B, N_query, k) in transpose mode and (B, k, N_query)
        otherwise. Each scan must have at least k reference points.
        """
        if len(ref) != len(query):
            raise ValueError("Reference and query batch sizes must match")
        distances, indices = [], []
        for r, q in zip(ref, query):
            if self.transpose_mode:
                r, q = r.T.contiguous(), q.T.contiguous()
            if not 0 < self.k <= r.shape[1]:
                raise ValueError(f"KNN needs at least {self.k} reference points")
            dist, idx = knn_ext.knn(r.float(), q.float(), self.k)
            idx = idx - 1
            if self.transpose_mode:
                dist, idx = dist.T.contiguous(), idx.T.contiguous()
            distances.append(dist)
            indices.append(idx)
        return torch.stack(distances), torch.stack(indices)
