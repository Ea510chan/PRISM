import torch
import torch.nn as nn
import torch.nn.functional as F
from prism.modules.layers import (
    VNLinear,
    VNLinearLeakyReLU,
    VNLeakyReLU,
    VNStdFeature,
)
from prism.modules.ops import index_select


class CorrelationNet(nn.Module):
    """Predict a rotation-invariant mixture of convolution kernels for each neighbor."""

    def __init__(
        self, in_channel, out_channel, hidden_unit=(8, 8), temp=1
    ):
        """Build a vector projection and pointwise MLP with out_channel kernel logits
        and softmax temperature temp.
        """
        super().__init__()
        self.vn_layer = VNLinearLeakyReLU(
            in_channel,
            out_channel * 2,
            share_nonlinearity=False,
            negative_slope=0.2,
        )
        self.hidden_unit = hidden_unit
        self.mlp_convs_hidden = nn.ModuleList()
        self.mlp_bns_hidden = nn.ModuleList()
        self.temp = temp

        hidden_unit = [] if hidden_unit is None else list(hidden_unit)
        hidden_unit.insert(0, out_channel * 2)
        hidden_unit.append(out_channel)
        for i in range(
            1, len(hidden_unit)
        ):  # from 1st hidden to next hidden to last hidden
            self.mlp_convs_hidden.append(
                nn.Conv1d(
                    hidden_unit[i - 1],
                    hidden_unit[i],
                    1,
                    bias=i == len(hidden_unit) - 1,
                )
            )
            if i < len(hidden_unit) - 1:
                self.mlp_bns_hidden.append(nn.BatchNorm1d(hidden_unit[i]))

    def forward(self, xyz):
        """Map local vectors of shape (N, C, 3, K) to kernel probabilities of shape (N,
        num_kernels, K).
        """
        N, _, _, K = xyz.size()
        scores = self.vn_layer(xyz)
        scores = torch.norm(
            scores, p=2, dim=2
        )  # transform rotation equivariant feats into rotation invariant feats
        for i, conv in enumerate(self.mlp_convs_hidden):
            if i < len(self.mlp_convs_hidden) - 1:
                scores = F.relu(self.mlp_bns_hidden[i](conv(scores)))
            else:  # if the output layer, no ReLU
                scores = conv(scores)
        scores = F.softmax(scores / self.temp, dim=1)
        return scores


class PAREConvBlock(nn.Module):
    """Encode local XYZ geometry as rotation-equivariant vector features."""

    def __init__(self, in_dim, out_dim, kernel_size, share_nonlinearity=False):
        """Build a bank of geometry kernels and project their pooled response to out_dim
        vector channels.
        """
        super().__init__()
        self.kernel_size = kernel_size
        self.score_net = CorrelationNet(
            in_channel=3, out_channel=self.kernel_size, hidden_unit=[self.kernel_size]
        )

        in_dim = in_dim + 2  # 1 + 2: [xyz, mean, cross]
        tensor1 = nn.init.kaiming_normal_(
            torch.empty(self.kernel_size, in_dim, out_dim // 2)
        ).contiguous()
        tensor1 = tensor1.permute(1, 0, 2).reshape(
            in_dim, self.kernel_size * out_dim // 2
        )
        self.weightbank = nn.Parameter(tensor1, requires_grad=True)

        self.relu = VNLeakyReLU(out_dim // 2, share_nonlinearity)
        self.unary = VNLinearLeakyReLU(out_dim // 2, out_dim)

    def forward(self, q_pts, s_pts, s_feats, neighbor_indices):
        """Encode each query point from its indexed support-point offsets.

        neighbor_indices has one row per query into s_pts. The initial block uses
        coordinates alone and accepts s_feats for compatibility with the residual
        blocks. Return (num_queries, out_dim, 3) features.
        """
        N, K = neighbor_indices.shape

        pts = (
            (s_pts[neighbor_indices] - q_pts[:, None]).unsqueeze(1).permute(0, 1, 3, 2)
        )  # [N, 1, 3, K]
        centers = pts.mean(-1, keepdim=True).repeat(1, 1, 1, K)
        cross = torch.cross(pts, centers, dim=2)
        local_feats = torch.cat(
            [pts, centers, cross], 1
        )  # [N, 3, 3, K] rotation equivariant spatial features

        scores = self.score_net(local_feats)  # [N, kernel_size,  K]

        pro_feats = torch.einsum("ncdk,cf->nfdk", local_feats, self.weightbank)
        pro_feats = pro_feats.reshape(N, self.kernel_size, -1, 3, K)
        pro_feats = (pro_feats * scores[:, :, None, None]).sum(1)  # [N, D/2, 3, K]

        normed_feats = F.normalize(pro_feats, p=2, dim=2)
        new_feats = normed_feats.mean(-1)
        new_feats = self.relu(new_feats)
        new_feats = self.unary(new_feats)  # [N, D, 3]

        return new_feats


class PAREConvResBlock(nn.Module):
    """Aggregate support features at query points with a geometry-weighted kernel and a
    residual shortcut.
    """

    def __init__(
        self,
        in_dim,
        out_dim,
        kernel_size,
        shortcut_linear=False,
        share_nonlinearity=False,
        conv_info=None,
    ):
        """Configure the kernel bank, optional shortcut projection and neighborhood
        features specified by conv_info.
        """
        super().__init__()
        self.kernel_size = kernel_size
        self.score_net = CorrelationNet(
            in_channel=3, out_channel=self.kernel_size, hidden_unit=[self.kernel_size]
        )

        self.conv_way = conv_info["conv_way"]
        self.use_xyz = conv_info["use_xyz"]
        conv_dim = in_dim * 2 if self.conv_way == "edge_conv" else in_dim
        if self.use_xyz:
            conv_dim += 1
        tensor1 = nn.init.kaiming_normal_(
            torch.empty(self.kernel_size, conv_dim, out_dim // 2)
        ).contiguous()
        tensor1 = tensor1.permute(1, 0, 2).reshape(
            conv_dim, self.kernel_size * out_dim // 2
        )
        self.weightbank = nn.Parameter(tensor1, requires_grad=True)

        self.relu = VNLeakyReLU(out_dim // 2, share_nonlinearity)
        self.shortcut_proj = (
            VNLinear(in_dim, out_dim) if shortcut_linear else nn.Identity()
        )
        self.unary = VNLinearLeakyReLU(out_dim // 2, out_dim)

    def forward(self, q_pts, s_pts, s_feats, neighbor_indices):
        """Aggregate support vectors into one residual feature per query.

        Each row of neighbor_indices indexes s_pts and s_feats. Its first neighbor
        supplies the shortcut. Return a tensor of shape (num_queries, out_dim, 3).
        """

        N, K = neighbor_indices.shape
        pts = (
            (s_pts[neighbor_indices] - q_pts[:, None]).unsqueeze(1).permute(0, 1, 3, 2)
        )  # N1 *1 * 3 * k
        center = pts.mean(-1, keepdim=True).repeat(1, 1, 1, K)
        cross = torch.cross(pts, center, dim=2)
        local_feats = torch.cat(
            [pts, center, cross], 1
        )  # [N, 3, 3, K] rotation equivariant spatial features
        scores = self.score_net(local_feats)
        neighbor_feats = s_feats[neighbor_indices, :].permute(0, 2, 3, 1)  # N1  D * 3 k
        identity = neighbor_feats[..., 0]
        identity = self.shortcut_proj(identity)
        if self.conv_way == "edge_conv":
            q_feats = neighbor_feats[..., 0:1]
            neighbor_feats = torch.cat([neighbor_feats - q_feats, neighbor_feats], 1)
        if self.use_xyz:
            neighbor_feats = torch.cat([neighbor_feats, pts], 1)
        pro_feats = torch.einsum("ncdk,cf->nfdk", neighbor_feats, self.weightbank)
        pro_feats = pro_feats.reshape(N, self.kernel_size, -1, 3, K)
        pro_feats = (pro_feats * scores[:, :, None, None]).sum(1)

        normed_feats = F.normalize(pro_feats, p=2, dim=2)
        new_feats = normed_feats.mean(-1)
        new_feats = self.relu(new_feats)
        new_feats = self.unary(new_feats)  # [N, D, 3]
        new_feats = new_feats + identity

        return new_feats


class PAREConvFPN(nn.Module):
    """Encode a point pyramid and decode fine descriptors for point-cloud matching.

    The coarse head provides rotation-invariant features for superpoint matching. The
    fine heads provide invariant descriptors, equivariant vectors and point matchability
    scores.
    """

    def __init__(
        self,
        init_dim,
        output_dim,
        kernel_size,
        share_nonlinearity=False,
        conv_way="edge_conv",
        use_xyz=True,
    ):
        """Build the PARE encoder, skip-connected decoder and matching heads.

        init_dim and output_dim set feature widths.
        """
        super().__init__()
        conv_info = {"conv_way": conv_way, "use_xyz": use_xyz}
        self.encoder2_1 = PAREConvBlock(
            1, init_dim // 3, kernel_size, share_nonlinearity=share_nonlinearity
        )
        self.encoder2_2 = PAREConvResBlock(
            init_dim // 3,
            2 * init_dim // 3,
            kernel_size,
            shortcut_linear=True,
            share_nonlinearity=share_nonlinearity,
            conv_info=conv_info,
        )
        self.encoder2_3 = PAREConvResBlock(
            2 * init_dim // 3,
            2 * init_dim // 3,
            kernel_size,
            shortcut_linear=False,
            share_nonlinearity=share_nonlinearity,
            conv_info=conv_info,
        )

        self.encoder3_1 = PAREConvResBlock(
            2 * init_dim // 3,
            4 * init_dim // 3,
            kernel_size,
            shortcut_linear=True,
            share_nonlinearity=share_nonlinearity,
            conv_info=conv_info,
        )
        self.encoder3_2 = PAREConvResBlock(
            4 * init_dim // 3,
            4 * init_dim // 3,
            kernel_size,
            shortcut_linear=False,
            share_nonlinearity=share_nonlinearity,
            conv_info=conv_info,
        )
        self.encoder3_3 = PAREConvResBlock(
            4 * init_dim // 3,
            4 * init_dim // 3,
            kernel_size,
            shortcut_linear=False,
            share_nonlinearity=share_nonlinearity,
            conv_info=conv_info,
        )

        self.encoder4_1 = PAREConvResBlock(
            4 * init_dim // 3,
            8 * init_dim // 3,
            kernel_size,
            shortcut_linear=True,
            share_nonlinearity=share_nonlinearity,
            conv_info=conv_info,
        )
        self.encoder4_2 = PAREConvResBlock(
            8 * init_dim // 3,
            8 * init_dim // 3,
            kernel_size,
            shortcut_linear=False,
            share_nonlinearity=share_nonlinearity,
            conv_info=conv_info,
        )
        self.encoder4_3 = PAREConvResBlock(
            8 * init_dim // 3,
            8 * init_dim // 3,
            kernel_size,
            shortcut_linear=False,
            share_nonlinearity=share_nonlinearity,
            conv_info=conv_info,
        )

        self.coarse_RI_head = VNLinear(8 * init_dim // 3, 8 * init_dim // 3)
        self.coarse_std_feature = VNStdFeature(
            8 * init_dim // 3,
            normalize_frame=True,
            share_nonlinearity=share_nonlinearity,
        )

        self.decoder3 = VNLinearLeakyReLU(
            12 * init_dim // 3,
            4 * init_dim // 3,
            share_nonlinearity=share_nonlinearity,
        )
        self.decoder2 = VNLinearLeakyReLU(
            6 * init_dim // 3,
            output_dim // 3,
            share_nonlinearity=share_nonlinearity,
        )
        self.RI_head = VNLinear(output_dim // 3, output_dim // 3)
        self.RE_head = VNLinear(output_dim // 3, output_dim // 3)

        self.fine_std_feature = VNStdFeature(
            output_dim // 3,
            normalize_frame=True,
            share_nonlinearity=share_nonlinearity,
        )

        self.matching_score_proj = nn.Linear(output_dim // 3 * 3, 1)

    def forward(self, data_dict):
        """Extract coarse and fine features from a stacked registration pair.

        data_dict contains points at each scale and neighbor, subsampling and upsampling
        indices. Feature rows preserve the stacked reference/source order at their
        respective scales.

        Return fine equivariant vectors, fine invariant descriptors, coarse invariant
        descriptors and fine matchability scores, in that order.
        """
        points_list = data_dict["points"]
        neighbors_list = data_dict["neighbors"]
        subsampling_list = data_dict["subsampling"]
        upsampling_list = data_dict["upsampling"]
        # Encode local geometry at successively coarser scales. The first block
        # at each scale gathers from the preceding, denser point set.
        feats_s1 = points_list[0][:, None]
        feats_s2 = self.encoder2_1(
            points_list[1], points_list[0], feats_s1, subsampling_list[0]
        )
        feats_s2 = self.encoder2_2(
            points_list[1], points_list[1], feats_s2, neighbors_list[1]
        )
        feats_s2 = self.encoder2_3(
            points_list[1], points_list[1], feats_s2, neighbors_list[1]
        )

        feats_s3 = self.encoder3_1(
            points_list[2], points_list[1], feats_s2, subsampling_list[1]
        )
        feats_s3 = self.encoder3_2(
            points_list[2], points_list[2], feats_s3, neighbors_list[2]
        )
        feats_s3 = self.encoder3_3(
            points_list[2], points_list[2], feats_s3, neighbors_list[2]
        )

        feats_s4 = self.encoder4_1(
            points_list[3], points_list[2], feats_s3, subsampling_list[2]
        )
        feats_s4 = self.encoder4_2(
            points_list[3], points_list[3], feats_s4, neighbors_list[3]
        )
        feats_s4 = self.encoder4_3(
            points_list[3], points_list[3], feats_s4, neighbors_list[3]
        )

        # Express coarse vectors in a learned local frame for superpoint matching.
        coarse_feats = self.coarse_RI_head(feats_s4)
        ri_feats_c, _ = self.coarse_std_feature(coarse_feats)

        ri_feats_c = ri_feats_c.reshape(ri_feats_c.shape[0], -1)

        # Propagate coarse context through nearest-neighbor upsampling and fuse
        # the encoder features saved at each decoder scale.
        up1 = upsampling_list[2]
        latent_s3 = index_select(feats_s4, up1[:, 0], dim=0)
        latent_s3 = torch.cat([latent_s3, feats_s3], dim=1)
        latent_s3 = self.decoder3(latent_s3)

        up2 = upsampling_list[1]
        latent_s2 = index_select(latent_s3, up2[:, 0], dim=0)
        latent_s2 = torch.cat([latent_s2, feats_s2], dim=1)
        latent_s2 = self.decoder2(latent_s2)

        # Fine matching needs invariant descriptors and matchability scores.
        # Local pose hypotheses also use vectors that rotate with the scan.
        ri_feats = self.RI_head(latent_s2)
        re_feats = self.RE_head(latent_s2)

        ri_feats_f, _ = self.fine_std_feature(ri_feats)
        ri_feats_f = ri_feats_f.reshape(ri_feats_f.shape[0], -1)
        m_scores = self.matching_score_proj(ri_feats_f).sigmoid().squeeze()
        return re_feats, ri_feats_f, ri_feats_c, m_scores
