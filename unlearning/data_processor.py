import torch
from logger import get_logger

logger = get_logger(__name__)


class DataProcessor:
    """Data processor for creating unlearned graph data."""
    
    def __init__(self, data, device):
        self.original_data = data
        self.device = device
        self.data = data.to(device)
        self.train_mask = data.train_mask.to(device)
        self.val_mask = data.val_mask.to(device)
        self.test_mask = data.test_mask.to(device)
    
    def create_unlearn_data(self, unlearn_nodes=None, unlearn_edges=None):
        if unlearn_nodes is not None:
            return self._create_node_unlearn_data(unlearn_nodes)
        elif unlearn_edges is not None:
            return self._create_edge_unlearn_data(unlearn_edges)
        else:
            raise ValueError("Either unlearn_nodes or unlearn_edges must be provided")
    
    def _create_node_unlearn_data(self, unlearn_nodes):
        unlearn_data = self.original_data.clone()
        new_train_mask = self.train_mask.clone()
        new_train_mask[unlearn_nodes] = False
        unlearn_data.train_mask = new_train_mask
        unlearn_data.val_mask = self.val_mask
        unlearn_data.test_mask = self.test_mask
        remaining_nodes = torch.where(new_train_mask)[0].to(self.device)
        return unlearn_data, remaining_nodes
    
    def _create_edge_unlearn_data(self, unlearn_edges):
        unlearn_data = self.original_data.clone()
        edge_index = self.data.edge_index
        edge_mask = torch.ones(edge_index.size(1), dtype=torch.bool, device=self.device)
        for i, edge in enumerate(unlearn_edges.t()):
            forward_mask = (edge_index[0] == edge[0]) & (edge_index[1] == edge[1])
            backward_mask = (edge_index[0] == edge[1]) & (edge_index[1] == edge[0])
            edge_mask = edge_mask & ~forward_mask & ~backward_mask
        new_edge_index = edge_index[:, edge_mask]
        unlearn_data.edge_index = new_edge_index
        unlearn_data.train_mask = self.train_mask
        unlearn_data.val_mask = self.val_mask
        unlearn_data.test_mask = self.test_mask
        return unlearn_data, new_edge_index
    
    def get_num_classes(self):
        return int(self.data.y.max().item()) + 1
    
    def get_num_features(self):
        return self.data.x.shape[1]
