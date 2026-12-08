import torch
import torch.nn as nn
import torch.nn.functional as F


EPS = 1e-9


class VNLinear(nn.Module):
    """Mix vector-neuron channels with weights shared across all three spatial
    components.
    """

    def __init__(self, in_channels, out_channels):
        """Create a bias-free projection from input to output vector channels."""
        super().__init__()
        self.map_to_feat = nn.Linear(in_channels, out_channels, bias=False)

    def forward(self, x):
        """Map (B, C_in, 3, ...) vectors to (B, C_out, 3, ...) vectors."""
        x_out = self.map_to_feat(x.transpose(1,-1)).transpose(1,-1)
        return x_out


class VNLeakyReLU(nn.Module):
    """Apply a rotation-equivariant leaky activation relative to learned directions."""

    def __init__(self, in_channels, share_nonlinearity=False, negative_slope=0.2):
        """Learn a direction per channel or share one direction across channels, using
        negative_slope for the negative component.
        """
        super().__init__()
        if share_nonlinearity:
            self.map_to_dir = nn.Linear(in_channels, 1, bias=False)
        else:
            self.map_to_dir = nn.Linear(in_channels, in_channels, bias=False)
        self.negative_slope = negative_slope

    def forward(self, x):
        """Attenuate the component opposing the learned direction in each (B, C, 3, ...)
        vector.
        """
        d = self.map_to_dir(x.transpose(1,-1)).transpose(1,-1)
        dotprod = (x*d).sum(2, keepdim=True)
        mask = (dotprod >= 0).float()
        d_norm_sq = (d*d).sum(2, keepdim=True)
        x_out = self.negative_slope * x + (1-self.negative_slope) * (mask*x + (1-mask)*(x-(dotprod/(d_norm_sq+EPS))*d))
        return x_out


class VNLinearLeakyReLU(nn.Module):
    """Project and normalize vector features before applying a learned directional
    activation.
    """

    def __init__(self, in_channels, out_channels, share_nonlinearity=False, negative_slope=0.2):
        """Configure vector-channel projections for features and activation directions,
        optionally sharing the latter.
        """
        super().__init__()
        self.negative_slope = negative_slope

        self.map_to_feat = nn.Linear(in_channels, out_channels, bias=False)
        if share_nonlinearity:
            self.map_to_dir = nn.Linear(in_channels, 1, bias=False)
        else:
            self.map_to_dir = nn.Linear(in_channels, out_channels, bias=False)

    def forward(self, x):
        """Return activated output vectors with the same batch, spatial and sample axes
        as x.
        """
        # Linear
        p = self.map_to_feat(x.transpose(1, -1)).transpose(1, -1)
        # Normalize each vector channel
        p = F.normalize(p + EPS, p=2, dim=2)
        # LeakyReLU
        d = self.map_to_dir(x.transpose(1, -1)).transpose(1, -1)

        dotprod = (p*d).sum(2, keepdims=True)
        mask = (dotprod >= 0).float()
        d_norm_sq = (d*d).sum(2, keepdims=True)
        x_out = self.negative_slope * p + (1-self.negative_slope) * (mask*p + (1-mask)*(p-(dotprod/(d_norm_sq+EPS))*d))
        return x_out


class VNStdFeature(nn.Module):
    """Express vector features in a learned local frame to obtain rotation-invariant
    coordinates.
    """

    def __init__(self, in_channels, normalize_frame=False, share_nonlinearity=False, negative_slope=0.2):
        """Build a frame predictor for (B, C, 3) inputs, orthonormalizing its axes when
        normalize_frame is enabled.
        """
        super().__init__()
        self.normalize_frame = normalize_frame

        self.vn1 = VNLinearLeakyReLU(in_channels, in_channels//2, share_nonlinearity=share_nonlinearity, negative_slope=negative_slope)
        self.vn2 = VNLinearLeakyReLU(in_channels//2, in_channels//4, share_nonlinearity=share_nonlinearity, negative_slope=negative_slope)
        if normalize_frame:
            self.vn_lin = nn.Linear(in_channels//4, 2, bias=False)
        else:
            self.vn_lin = nn.Linear(in_channels//4, 3, bias=False)

    def forward(self, x):
        """Return features expressed in the predicted frame and the frame itself for
        input vectors shaped (B, C, 3).
        """

        z0 = x
        z0 = self.vn1(z0)
        z0 = self.vn2(z0)
        z0 = self.vn_lin(z0.transpose(1, -1)).transpose(1, -1)

        if self.normalize_frame:
            v1 = z0[:, 0, :]
            v1_norm = torch.sqrt((v1*v1+EPS).sum(1, keepdims=True))
            u1 = v1 / (v1_norm+EPS)
            v2 = z0[:, 1, :]
            v2 = v2 - (v2*u1).sum(1, keepdims=True)*u1
            v2_norm = torch.sqrt((v2*v2+EPS).sum(1, keepdims=True))
            u2 = v2 / (v2_norm+EPS)

            # compute the cross product of the two output vectors
            u3 = torch.cross(u1, u2)
            z0 = torch.stack([u1, u2, u3], dim=1).transpose(1, 2)
        else:
            z0 = z0.transpose(1, 2)

        x_std = torch.einsum('bij,bjk->bik', x, z0)
        return x_std, z0
