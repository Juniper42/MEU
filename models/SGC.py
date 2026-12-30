import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SGConv


class SGC(nn.Module):
    """Simplifying Graph Convolutional Network."""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=5, dropout=0.5, K=5):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.dropout = dropout
        self.K = K
        self.convs = nn.ModuleList([
            SGConv(input_dim, output_dim, K=self.K, cached=False)
        ])

    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        for conv in self.convs:
            x = conv(x, edge_index)
        return x
