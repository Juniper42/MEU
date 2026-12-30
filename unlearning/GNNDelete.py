import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch_geometric.utils import k_hop_subgraph
from logger import get_logger
from data_loader import negative_sampling
from utils import ParameterBreakdown, count_model_parameters

logger = get_logger(__name__)


def _del_operator_param_count(out_dim: int) -> int:
    """A `DelOperator` is an MLP `Linear(d, d) -> ReLU -> Linear(d, d)`.

    Parameters: `d*d + d + d*d + d = 2*d^2 + 2*d`.
    """
    return 2 * out_dim * out_dim + 2 * out_dim


def _collect_conv_out_dims(model) -> list:
    """Read per-layer output dimensions from a model that exposes `convs`."""
    dims = []
    for conv in model.convs:
        if hasattr(conv, 'out_channels'):
            out_dim = conv.out_channels
            if hasattr(conv, 'heads'):
                out_dim *= conv.heads
        elif hasattr(conv, 'nn'):
            out_dim = conv.nn[2].out_features
        else:
            raise TypeError(f"Cannot determine output dimension for layer {type(conv)}")
        dims.append(out_dim)
    return dims


class DelOperator(nn.Module):
    """Simple MLP for transforming node representations."""
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.ReLU(),
            nn.Linear(output_dim, output_dim)
        )

    def forward(self, x):
        return self.mlp(x)


class GNNDeleteModel(nn.Module):
    """GNN wrapper with DEL operators for unlearning."""
    def __init__(self, original_model):
        super().__init__()
        self.original_model = original_model
        self.convs = original_model.convs
        self.num_layers = len(self.convs)
        
        layer_dims = []
        in_dim = original_model.input_dim
        
        for i, conv in enumerate(self.convs):
            if hasattr(conv, 'out_channels'):
                out_dim = conv.out_channels
                if hasattr(conv, 'heads'):
                    out_dim *= conv.heads
            elif hasattr(conv, 'nn'):
                out_dim = conv.nn[2].out_features
            else:
                raise TypeError(f"Cannot determine output dimension for layer {i} of type {type(conv)}")
            layer_dims.append((in_dim, out_dim))
            in_dim = out_dim

        self.del_operators = nn.ModuleList()
        for _, out_dim in layer_dims:
            self.del_operators.append(DelOperator(out_dim, out_dim))

    def forward(self, x, edge_index, neighborhood_mask):
        """Forward pass with DEL operators applied to neighborhood nodes."""
        intermediate_activations = []
        h = x
        for i in range(self.num_layers):
            h = self.convs[i](h, edge_index)
            if i < self.num_layers - 1:
                if hasattr(self.original_model, 'dropout'):
                    h = F.dropout(h, p=self.original_model.dropout, training=self.training)
                if hasattr(self.original_model, 'bns') and i < len(self.original_model.bns):
                    h = self.original_model.bns[i](h)
                if not isinstance(self.convs[i], nn.ModuleList) and not isinstance(self.convs[i], nn.Sequential):
                    h = F.relu(h)
            
            h_del = self.del_operators[i](h[neighborhood_mask])
            h = h.clone()
            h[neighborhood_mask] = h_del
            
            intermediate_activations.append(h)
        
        if hasattr(self.original_model, 'lin'):
            out = self.original_model.lin(h)
        else:
            out = h

        return out, intermediate_activations


class FinalGNNDeleteWrapper(nn.Module):
    """Wrapper for GNNDelete model evaluation."""
    def __init__(self, model, mask):
        super().__init__()
        self.model = model
        self.mask = mask
        if hasattr(model.original_model, 'input_dim'):
            self.input_dim = model.original_model.input_dim
        if hasattr(model.original_model, 'output_dim'):
            self.output_dim = model.original_model.output_dim

    def forward(self, x, edge_index):
        self.model.eval()
        with torch.no_grad():
            output, _ = self.model(x, edge_index, self.mask)
        return output

    def to(self, device):
        self.model = self.model.to(device)
        self.mask = self.mask.to(device)
        return super().to(device)


class GNNDelete:
    """GNNDelete unlearning method using DEL operators."""
    
    def __init__(self, args, device):
        self.args = args
        self.device = device

    def get_original_activations(self, model, x, edge_index):
        """Get intermediate activations from original model."""
        model.eval()
        intermediate_activations = []
        with torch.no_grad():
            h = x
            for i in range(len(model.convs)):
                h = model.convs[i](h, edge_index)
                if i < len(model.convs) - 1:
                    if hasattr(model, 'dropout'):
                        h = F.dropout(h, p=model.dropout, training=model.training)
                    if hasattr(model, 'bns') and i < len(model.bns):
                        h = model.bns[i](h)
                    if not isinstance(model.convs[i], nn.ModuleList) and not isinstance(model.convs[i], nn.Sequential):
                        h = F.relu(h)
                intermediate_activations.append(h)
        return intermediate_activations

    def unlearn(self, original_model, unlearned_data, output_dim, input_dim,
                unlearn_nodes=None, unlearn_edges=None):
        start_time = time.time()
        
        unlearned_data = unlearned_data.to(self.device)
        x, edge_index = unlearned_data.x, unlearned_data.edge_index
        
        for param in original_model.parameters():
            param.requires_grad = False
        original_model.eval()

        unlearned_model = GNNDeleteModel(original_model).to(self.device)
        
        if unlearn_nodes is not None:
            nodes_to_unlearn_from = unlearn_nodes.to(self.device)
            if unlearn_edges is not None:
                logger.info(f"Node unlearning: {unlearn_edges.size(1)} edges will be removed")
        elif unlearn_edges is not None:
            nodes_to_unlearn_from = torch.unique(unlearn_edges.flatten()).to(self.device)
            logger.info(f"Edge unlearning: removing {unlearn_edges.size(1)} edges")
        else:
            raise ValueError("Must provide unlearn_nodes or unlearn_edges")

        if unlearn_edges is not None:
            edges_to_delete = unlearn_edges.to(self.device)
        else:
            edges_to_delete = torch.empty((2, 0), dtype=torch.long, device=self.device)

        if nodes_to_unlearn_from.numel() == 0:
            neighborhood_nodes_subset = torch.tensor([], dtype=torch.long, device=self.device)
        else:
            gnndelete_hops = getattr(self.args, 'gnndelete_hops', None)
            num_hops = int(gnndelete_hops) if gnndelete_hops is not None else int(self.args.num_layers)
            neighborhood_nodes_subset, _, _, _ = k_hop_subgraph(
                node_idx=nodes_to_unlearn_from,
                num_hops=num_hops,
                edge_index=edge_index,
                relabel_nodes=False,
                num_nodes=x.size(0)
            )
        neighborhood_mask = torch.zeros(x.size(0), dtype=torch.bool, device=self.device)
        neighborhood_mask[neighborhood_nodes_subset] = True

        original_activations = self.get_original_activations(original_model, x, edge_index)
        
        non_edges = negative_sampling(
            unlearned_data.edge_index,
            unlearned_data.num_nodes,
            edges_to_delete.size(1)
        ).to(self.device)

        optimizer = Adam(unlearned_model.del_operators.parameters(), lr=self.args.gnndelete_lr)
        loss_fn = nn.MSELoss()

        logger.info(f"Training GNNDelete for {self.args.gnndelete_epochs} epochs...")
        for epoch in range(self.args.gnndelete_epochs):
            unlearned_model.train()
            optimizer.zero_grad()

            _, unlearned_activations = unlearned_model(x, edge_index, neighborhood_mask)
            
            total_loss = 0.0
            
            for l in range(unlearned_model.num_layers):
                h_l_orig = original_activations[l]
                h_l_unlearn = unlearned_activations[l]

                # DEC loss: align forget representations with random non-edges
                loss_dec = torch.tensor(0.0, device=self.device)
                if edges_to_delete.size(1) > 0:
                    unlearn_rep = torch.cat([
                        h_l_unlearn[edges_to_delete[0]],
                        h_l_unlearn[edges_to_delete[1]]
                    ], dim=1)
                    
                    random_rep = torch.cat([
                        h_l_orig[non_edges[0]],
                        h_l_orig[non_edges[1]]
                    ], dim=1)
                    
                    loss_dec = loss_fn(unlearn_rep, random_rep)

                # NI loss: maintain neighborhood consistency
                orig_neighborhood_rep = h_l_orig[neighborhood_mask]
                unlearn_neighborhood_rep = h_l_unlearn[neighborhood_mask]
                loss_ni = loss_fn(orig_neighborhood_rep, unlearn_neighborhood_rep)

                layer_loss = self.args.gnndelete_alpha * loss_dec + (1 - self.args.gnndelete_alpha) * loss_ni
                total_loss += layer_loss

            total_loss.backward()
            optimizer.step()

            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch [{epoch+1}/{self.args.gnndelete_epochs}], Loss: {total_loss.item():.4f}")

        unlearn_time = time.time() - start_time
        logger.info(f"GNNDelete completed in {unlearn_time:.4f}s")

        final_model = self.create_final_model(unlearned_model, neighborhood_mask)
        return final_model, unlearn_time

    def create_final_model(self, trained_model, neighborhood_mask):
        """Create wrapper for evaluation."""
        return FinalGNNDeleteWrapper(trained_model, neighborhood_mask)

    @staticmethod
    def count_adjusted_parameters(args, *, num_features, num_classes, trained_model=None):
        """Only the DEL operators (one per conv layer) are tuned."""
        from train import get_model as _get_model
        base = trained_model if trained_model is not None else _get_model(
            args.model, num_features, args.hidden_dim, num_classes, args
        )
        out_dims = _collect_conv_out_dims(base)
        module_params = sum(_del_operator_param_count(d) for d in out_dims)
        return ParameterBreakdown(
            'GNNDelete',
            base_params=0,
            module_params=module_params,
        )
