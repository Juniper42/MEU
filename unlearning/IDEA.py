import time
import torch
import torch.nn.functional as F
from torch.autograd import grad
from train import get_model
from .data_processor import DataProcessor
from logger import get_logger
from utils import ParameterBreakdown, count_model_parameters

logger = get_logger(__name__)


class IDEA:
    """IDEA with certified privacy guarantees."""
    
    def __init__(self, args, device):
        self.args = args
        self.device = device
        self.iteration = args.idea_iteration
        self.damp = args.idea_damp
        self.scale = args.idea_scale
        self.gaussian_std = args.idea_gaussian_std
        self.gaussian_mean = args.idea_gaussian_mean
        self.lipschitz_constant = args.idea_l
        self.strong_convexity = args.idea_lambda
        self.loss_bound = args.idea_c
    
    def add_gaussian_noise(self, tensor):
        """Add Gaussian noise for differential privacy."""
        noise = torch.randn_like(tensor) * self.gaussian_std + self.gaussian_mean
        return tensor + noise
    
    def compute_loss_with_regularization(self, model, data, nodes, criterion):
        """Compute loss with L2 regularization."""
        output = model(data.x, data.edge_index)

        if self.args.downstream_task == 'link':
            node_embeddings = output[nodes]
            base_loss = torch.norm(node_embeddings, p=2)
        else:
            if data.y.ndim == 2:
                base_loss = F.binary_cross_entropy_with_logits(output[nodes], data.y[nodes])
            else:
                base_loss = criterion(output[nodes], data.y[nodes])

        l2_reg = 0
        for param in model.parameters():
            l2_reg += torch.norm(param, p=2)

        total_loss = base_loss + self.strong_convexity * l2_reg
        return total_loss
    
    def compute_gradients(self, model, data, nodes, criterion):
        """Compute gradients with Gaussian noise."""
        model.train()

        loss = self.compute_loss_with_regularization(model, data, nodes, criterion)
        gradients = grad(loss, model.parameters(), create_graph=False)

        grad_vector = torch.cat([g.view(-1) for g in gradients])
        grad_vector = self.add_gaussian_noise(grad_vector)

        return grad_vector
    
    def hvp_with_damping(self, model, data, train_mask, grad_vector, criterion):
        """Hessian-vector product with damping and noise."""
        model.train()

        loss = self.compute_loss_with_regularization(model, data, train_mask, criterion)
        train_gradients = grad(loss, model.parameters(), create_graph=True)

        grad_grad_dot = 0
        for g1, g2 in zip(train_gradients, self._vector_to_parameters(grad_vector, model)):
            grad_grad_dot += torch.sum(g1 * g2)

        hvp_gradients = grad(grad_grad_dot, model.parameters(), retain_graph=False)

        hvp_vector = torch.cat([g.view(-1) if g is not None else torch.zeros_like(p.view(-1))
                              for g, p in zip(hvp_gradients, model.parameters())])

        with torch.no_grad():
            hvp_vector += self.damp * grad_vector
            hvp_vector = self.add_gaussian_noise(hvp_vector)

        return hvp_vector
    
    def _vector_to_parameters(self, vector, model):
        """Convert flat vector to parameter list."""
        params = []
        pointer = 0
        
        for param in model.parameters():
            num_params = param.numel()
            params.append(vector[pointer:pointer + num_params].view(param.shape))
            pointer += num_params
        
        return params
    
    def conjugate_gradient_with_certification(self, model, data, train_mask, grad_vector, criterion):
        """Conjugate gradient with certification bound computation."""
        x = torch.zeros_like(grad_vector)
        r = grad_vector.clone()
        p = r.clone()

        residual_norms = []

        for i in range(self.iteration):
            Ap = self.hvp_with_damping(model, data, train_mask, p, criterion)

            with torch.no_grad():
                r_dot_r = torch.dot(r, r)
                p_dot_Ap = torch.dot(p, Ap)

                if p_dot_Ap.item() < 1e-10:
                    break

                alpha = r_dot_r / p_dot_Ap

                x += alpha * p

                r_new = r - alpha * Ap
                residual_norm = torch.norm(r_new)
                residual_norms.append(residual_norm.item())

                if residual_norm < 1e-6:
                    break

                beta = torch.dot(r_new, r_new) / r_dot_r
                p = r_new + beta * p
                r = r_new

            if i % 10 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

        certification_bound = self.compute_certification_bound(residual_norms)
        return x, certification_bound
    
    def compute_certification_bound(self, residual_norms):
        """Compute certification bound based on residual norms."""
        if not residual_norms:
            return float('inf')
        
        final_residual = residual_norms[-1]
        noise_level = self.gaussian_std
        
        bound = (self.loss_bound * final_residual + noise_level) / self.strong_convexity
        return bound
    
    def compute_influence_with_certification(self, model, data, train_mask, unlearn_nodes, criterion):
        """Compute influence with certification bound."""
        logger.info("Computing gradients for unlearn nodes with noise...")
        
        unlearn_gradients = self.compute_gradients(model, data, unlearn_nodes, criterion)
        
        logger.info("Solving inverse Hessian with certification...")
        influence_vector, cert_bound = self.conjugate_gradient_with_certification(
            model, data, train_mask, unlearn_gradients, criterion
        )

        with torch.no_grad():
            influence_vector *= self.scale

        logger.info(f"Certification bound: {cert_bound:.6f}")
        return influence_vector, cert_bound
    
    def apply_influence_update_with_clipping(self, model, influence_vector):
        """Apply influence update with gradient clipping."""
        param_updates = self._vector_to_parameters(influence_vector, model)
        
        total_norm = torch.norm(influence_vector)
        
        max_norm = 1.0
        if total_norm > max_norm:
            clip_coeff = max_norm / total_norm
            influence_vector *= clip_coeff
            param_updates = self._vector_to_parameters(influence_vector, model)
            logger.info(f"Clipped gradient norm from {total_norm:.4f} to {max_norm}")
        
        with torch.no_grad():
            for param, update in zip(model.parameters(), param_updates):
                param.data -= update
    
    def unlearn(self, original_model, unlearned_data, num_classes, num_features,
               unlearn_nodes=None, unlearn_edges=None):
        """Main IDEA unlearning pipeline."""
        start_time = time.time()
        
        data_processor = DataProcessor(unlearned_data, self.device)
        
        unlearned_model = get_model(
            self.args.model, num_features, self.args.hidden_dim, num_classes, self.args
        ).to(self.device)
        unlearned_model.load_state_dict(original_model.state_dict())
        
        data = unlearned_data.to(self.device)
        train_mask = data.train_mask
        criterion = F.cross_entropy
        
        if unlearn_edges is not None:
            edge_index = data.edge_index
            affected_nodes = set()
            
            for edge in unlearn_edges.t():
                affected_nodes.add(edge[0].item())
                affected_nodes.add(edge[1].item())
            
            unlearn_nodes = torch.tensor(list(affected_nodes), dtype=torch.long).to(self.device)
        
        if unlearn_nodes is None:
            raise ValueError("unlearn_nodes must be provided for IDEA")
        
        unlearn_nodes = unlearn_nodes.to(self.device)
        logger.info(f"Starting IDEA unlearning for {len(unlearn_nodes)} nodes...")
        
        influence_vector, certification_bound = self.compute_influence_with_certification(
            unlearned_model, data, train_mask, unlearn_nodes, criterion
        )
        
        logger.info("Applying influence update with clipping...")
        self.apply_influence_update_with_clipping(unlearned_model, influence_vector)
        
        unlearn_time = time.time() - start_time
        logger.info(f"IDEA unlearning completed in {unlearn_time:.2f}s")
        
        self._certification_bound = certification_bound
        self._influence_magnitude = torch.norm(influence_vector).item()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return unlearned_model, unlearn_time

    @staticmethod
    def count_adjusted_parameters(args, *, num_features, num_classes, trained_model=None):
        """IDEA's CG + clipping step updates every base-model parameter."""
        base = trained_model if trained_model is not None else get_model(
            args.model, num_features, args.hidden_dim, num_classes, args
        )
        return ParameterBreakdown('IDEA', base_params=count_model_parameters(base))
