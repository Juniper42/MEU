import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class GAT(nn.Module):
    """Graph Attention Network with multi-head attention"""
    
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2, 
                 dropout=0.5, num_heads=8, concat=True):
        super(GAT, self).__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.num_heads = num_heads
        
        self.convs = nn.ModuleList()
        
        # 第一层
        self.convs.append(GATConv(
            input_dim, hidden_dim // num_heads, 
            heads=num_heads, dropout=dropout, concat=concat
        ))
        
        # 隐藏层
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(
                hidden_dim, hidden_dim // num_heads,
                heads=num_heads, dropout=dropout, concat=concat
            ))
        
        # 输出层
        if num_layers > 1:
            self.convs.append(GATConv(
                hidden_dim, output_dim,
                heads=1, dropout=dropout, concat=False
            ))
        else:
            self.convs[0] = GATConv(
                input_dim, output_dim,
                heads=1, dropout=dropout, concat=False
            )
    
    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        # 输出层
        x = self.convs[-1](x, edge_index)
        return x
