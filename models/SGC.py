import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SGConv


class SGC(nn.Module):
    """Simplifying Graph Convolutional Networks"""
    
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.5, K=2):
        super(SGC, self).__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.dropout = dropout
        self.K = K  # SGC的跳数参数
        self.convs = nn.ModuleList()
        
        # SGC直接从输入到输出
        self.convs.append(SGConv(input_dim, output_dim, K=self.K, cached=True))
    
    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        for conv in self.convs:
            x = conv(x, edge_index)
        return x
