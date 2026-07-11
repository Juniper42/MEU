import time
import torch
import torch.nn.functional as F
from torch.autograd import grad
from train import get_model
from .data_processor import DataProcessor
from logger import get_logger
from utils import ParameterBreakdown, count_model_parameters

logger = get_logger(__name__)


class GIF:
    """Graph Influence Function for training-free unlearning."""
    
    def __init__(self, args, device):
        self.args = args
        self.device = device
        self.iteration = args.gif_iteration
        self.damp = args.gif_damp
        self.scale = args.gif_scale
    
    def compute_gradients(self, model, data, nodes, criterion):
        """Compute gradients for specified nodes."""
        model.train()
        output = model(data.x, data.edge_index)

        if self.args.downstream_task == 'link':
            node_embeddings = output[nodes]
            loss = torch.norm(node_embeddings, p=2)
        else:
            if data.y.ndim == 2:
                loss = F.binary_cross_entropy_with_logits(output[nodes], data.y[nodes])
            else:
                loss = criterion(output[nodes], data.y[nodes])

        gradients = grad(loss, model.parameters(), create_graph=False)
        return gradients
    
    def hvps(self, model, data, train_mask, criterion, h_estimate):
        """Hessian-vector products for Newton method."""
        model.train()
        output = model(data.x, data.edge_index)

        if self.args.downstream_task == 'link':
            node_embeddings = output[train_mask]
            loss = torch.norm(node_embeddings, p=2)
        else:
            if data.y.ndim == 2:
                loss = F.binary_cross_entropy_with_logits(output[train_mask], data.y[train_mask])
            else:
                loss = criterion(output[train_mask], data.y[train_mask])

        train_gradients = grad(loss, model.parameters(), create_graph=True)
        
        element_product = 0
        for grad_elem, h_elem in zip(train_gradients, h_estimate):
            element_product += torch.sum(grad_elem * h_elem)
        
        hv_tuple = grad(element_product, model.parameters(), retain_graph=False)
        return hv_tuple
    
    def _vector_to_parameters(self, vector, model):
        """Convert flat vector to parameter list."""
        params = []
        pointer = 0
        
        for param in model.parameters():
            num_params = param.numel()
            params.append(vector[pointer:pointer + num_params].view(param.shape))
            pointer += num_params

        return params
    
    def newton_method(self, model, data, train_mask, grad1, grad2, criterion):
        """Newton method for inverse Hessian approximation."""
        with torch.no_grad():
            v = tuple((g1 - g2).detach() for g1, g2 in zip(grad1, grad2))
            h_estimate = tuple((g1 - g2).detach() for g1, g2 in zip(grad1, grad2))

        for i in range(self.iteration):
            hv = self.hvps(model, data, train_mask, criterion, h_estimate)
            
            with torch.no_grad():
                h_estimate_new = tuple(
                    v_elem + (1 - self.damp) * h_elem - hv_elem / self.scale
                    for v_elem, h_elem, hv_elem in zip(v, h_estimate, hv)
                )
            
            h_norm = sum(torch.norm(h).item() for h in h_estimate)
            if torch.isnan(torch.tensor(h_norm)) or h_norm > 1e6:
                logger.info(f"Numerical instability at iteration {i}, breaking...")
                break
        return h_estimate
    
    def compute_influence(self, model, data, train_mask, unlearn_nodes, original_data, criterion):
        """Compute influence function for unlearning."""
        logger.info("Computing gradients for influence function...")
        
        grad1 = self.compute_gradients(model, original_data, unlearn_nodes, criterion)
        
        model_params = [p for p in model.parameters() if p.requires_grad]
        grad2 = tuple(torch.zeros_like(p) for p in model_params)
        
        logger.info("Solving inverse Hessian using Newton method...")
        h_estimate_tuple = self.newton_method(
            model, data, train_mask, grad1, grad2, criterion
        )
        
        with torch.no_grad():
            params_change = tuple(h / self.scale for h in h_estimate_tuple)
        
        return params_change
    
    def apply_influence_update(self, model, params_change):
        """Apply computed parameter updates."""
        with torch.no_grad():
            for param, change in zip(model.parameters(), params_change):
                param.data += change
    
    def unlearn(self, original_model, original_data, num_classes, num_features,
               unlearn_nodes=None, unlearn_edges=None):
        """Main GIF unlearning pipeline."""
        start_time = time.time()
        
        data_processor = DataProcessor(original_data, self.device)
        unlearned_data, _ = data_processor.create_unlearn_data(
            unlearn_nodes=unlearn_nodes, unlearn_edges=unlearn_edges
        )
        
        unlearned_model = get_model(
            self.args.model, num_features, self.args.hidden_dim, num_classes, self.args
        ).to(self.device)
        unlearned_model.load_state_dict(original_model.state_dict())
        
        original_data_gpu = original_data.to(self.device)
        unlearned_data_gpu = unlearned_data.to(self.device)
        train_mask = original_data_gpu.train_mask
        criterion = F.cross_entropy
        
        if unlearn_edges is not None:
            affected_nodes = set()
            for edge in unlearn_edges.t():
                affected_nodes.add(edge[0].item())
                affected_nodes.add(edge[1].item())
            unlearn_nodes = torch.tensor(list(affected_nodes), dtype=torch.long).to(self.device)
        
        if unlearn_nodes is None:
            raise ValueError("unlearn_nodes must be provided for GIF")
        
        unlearn_nodes = unlearn_nodes.to(self.device)
        logger.info(f"Starting GIF unlearning for {len(unlearn_nodes)} nodes...")
        
        params_change = self.compute_influence(
            unlearned_model, unlearned_data_gpu, train_mask, unlearn_nodes, 
            original_data_gpu, criterion
        )
        
        logger.info("Applying influence update...")
        self.apply_influence_update(unlearned_model, params_change)
        
        unlearn_time = time.time() - start_time
        logger.info(f"GIF unlearning completed in {unlearn_time:.2f}s")

        return unlearned_model, unlearn_time

    @staticmethod
    def count_adjusted_parameters(args, *, num_features, num_classes, trained_model=None):
        """The influence-function update touches every base-model parameter."""
        base = trained_model if trained_model is not None else get_model(
            args.model, num_features, args.hidden_dim, num_classes, args
        )
        return ParameterBreakdown('GIF', base_params=count_model_parameters(base))
