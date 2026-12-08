import torch.nn as nn
from prism.modules.transformer.rpe_transformer import RPETransformerLayer
from prism.modules.transformer.vanilla_transformer import TransformerLayer


def _check_block_type(block):
    """Raise ValueError unless the block selects self-attention or cross-attention."""
    if block not in ['self', 'cross']:
        raise ValueError('Unsupported block type "{}".'.format(block))


class RPEConditionalTransformer(nn.Module):
    """Apply a sequence of geometry-aware self-attention and cross-cloud attention
    blocks to paired point features.
    """

    def __init__(self, blocks, d_model, num_heads, dropout=None, activation_fn='ReLU'):
        """Build the requested block sequence. Cross-attention updates the first stream,
        then updates the second from the result.
        """
        super().__init__()
        self.blocks = blocks
        layers = []
        for block in self.blocks:
            _check_block_type(block)
            if block == 'self':
                layers.append(RPETransformerLayer(d_model, num_heads, dropout=dropout, activation_fn=activation_fn))
            else:
                layers.append(TransformerLayer(d_model, num_heads, dropout=dropout, activation_fn=activation_fn))
        self.layers = nn.ModuleList(layers)

    def forward(self, feats0, feats1, embeddings0, embeddings1, masks0=None, masks1=None):
        """Return both updated feature streams.

        embeddings0 and embeddings1 supply within-cloud relative positions to
        self-attention. True entries in the optional masks exclude memory points.
        """
        for i, block in enumerate(self.blocks):
            if block == 'self':
                feats0, _ = self.layers[i](feats0, feats0, embeddings0, memory_masks=masks0)
                feats1, _ = self.layers[i](feats1, feats1, embeddings1, memory_masks=masks1)
            else:
                feats0, _ = self.layers[i](feats0, feats1, memory_masks=masks1)
                feats1, _ = self.layers[i](feats1, feats0, memory_masks=masks0)
        return feats0, feats1
