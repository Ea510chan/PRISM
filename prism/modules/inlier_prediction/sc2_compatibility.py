import torch
import torch.nn as nn


class SC2Compatibility(nn.Module):
    """Score anchor matches by second-order geometric consistency (SC2)."""

    def __init__(self, sigma_d):
        """Set the distance tolerance sigma_d of the second-order compatibility graph."""
        super().__init__()
        self.sigma_spat = nn.Parameter(torch.tensor(sigma_d).float(), requires_grad=False)
        self.num_iterations = 10

    def forward(self, ref_keypts: torch.Tensor, src_keypts: torch.Tensor):
        """Return one spectral consistency score per aligned reference/source anchor pair."""
        with torch.no_grad():
            geo_compatibility = self.second_order_compatibility(ref_keypts, src_keypts)  # (1, N, N)
        return self.cal_leading_eigenvector(geo_compatibility).squeeze()

    def cal_leading_eigenvector(self, M):
        """Return the leading eigenvector of each (bs, N, N) compatibility matrix,
        computed by power iteration, as a (bs, N) tensor.
        """
        leading_eig = torch.ones_like(M[:, :, 0:1])
        leading_eig_last = leading_eig
        for i in range(self.num_iterations):
            leading_eig = torch.bmm(M, leading_eig)
            leading_eig = leading_eig / (torch.norm(leading_eig, dim=1, keepdim=True) + 1e-6)
            if torch.allclose(leading_eig, leading_eig_last):
                break
            leading_eig_last = leading_eig
        return leading_eig.squeeze(-1)

    def second_order_compatibility(self, ref_keypts: torch.Tensor, src_keypts: torch.Tensor):
        """Return a (1, N, N) affinity counting shared compatible neighbors for
        geometrically consistent anchor pairs.
        """

        ref_dists = torch.cdist(ref_keypts, ref_keypts)  # (N, N)
        src_dists = torch.cdist(src_keypts, src_keypts)  # (M, M)

        SC_measure = torch.abs(ref_dists - src_dists)
        hard_SC_measure = (SC_measure < self.sigma_spat).float()
        hard_SC_measure = hard_SC_measure.fill_diagonal_(0.0).unsqueeze(0)  # (1, N, N)

        hard_SC_measure_tight = (SC_measure < self.sigma_spat * 0.5).float()
        hard_SC_measure_tight = hard_SC_measure_tight.fill_diagonal_(0.0).unsqueeze(0)  # (1, N, N)

        SC2_measure = hard_SC_measure * torch.matmul(hard_SC_measure_tight, hard_SC_measure_tight.transpose(-1, -2))

        return SC2_measure
