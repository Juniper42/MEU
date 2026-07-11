"""
LightGU (Lightweight Graph Unlearning) implementation.
Uses DoRA (Weight-Decomposed Low-Rank Adaptation) for efficient parameter updates.
"""

import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch_geometric.utils import k_hop_subgraph
from logger import get_logger
from utils import ParameterBreakdown, count_model_parameters
import numpy as np

logger = get_logger(__name__)


class DoRAModule(nn.Module):
    """
    DoRA decomposes weights into magnitude and direction: W = m * V.
    The direction matrix V is normalized, and low-rank updates are applied via LoRA.
    """
    def __init__(self, original_weight, rank, alpha_scale=1.0):
        super().__init__()
        
        out_features, in_features = original_weight.shape
        self.rank = rank
        self.alpha_scale = alpha_scale / rank
        
        with torch.no_grad():
            self.m0 = torch.norm(original_weight, p='fro')
            self.V0 = original_weight / self.m0
        
        self.lora_A = nn.Parameter(torch.randn(out_features, rank) * 0.01)
        self.lora_B = nn.Parameter(torch.randn(rank, in_features) * 0.01)
        self.delta_m = nn.Parameter(torch.zeros(1))
        
        self.register_buffer('V0_buffer', self.V0.clone())
        self.register_buffer('m0_buffer', self.m0.clone())
    
    def forward(self):
        """Compute updated weights: W' = m' * V' where V' is normalized direction."""
        delta_V = self.alpha_scale * torch.mm(self.lora_A, self.lora_B)
        V_new = self.V0_buffer + delta_V
        V_normalized = V_new / torch.norm(V_new, p='fro')
        m_new = self.m0_buffer + self.delta_m
        return m_new * V_normalized


class FinalLightGUWrapper(nn.Module):
    """Wrapper for LightGU model evaluation with consistent interface."""
    
    def __init__(self, model):
        super().__init__()
        self.model = model
        if hasattr(model, 'input_dim'):
            self.input_dim = model.input_dim
        if hasattr(model, 'output_dim'):
            self.output_dim = model.output_dim
    
    def forward(self, x, edge_index):
        self.model.eval()
        with torch.no_grad():
            return self.model(x, edge_index)
    
    def to(self, device):
        self.model = self.model.to(device)
        return super().to(device)


class LightGUGNNModel(nn.Module):
    """
    GNN wrapper that applies DoRA weight updates during forward pass.
    Handles multiple GNN architectures (GCN, GAT, GIN, SGC).
    """
    def __init__(self, original_model, forget_nodes, k_hop, args):
        super().__init__()
        self.original_model = original_model
        self.args = args
        self.forget_nodes = forget_nodes
        
        if hasattr(original_model, 'input_dim'):
            self.input_dim = original_model.input_dim
        if hasattr(original_model, 'output_dim'):
            self.output_dim = original_model.output_dim
        if hasattr(original_model, 'dropout'):
            self.dropout = original_model.dropout
        
        self.convs = original_model.convs
        self.num_layers = len(self.convs)
        
        self.dora_modules = nn.ModuleList()
        for i, conv in enumerate(self.convs):
            original_weight = self._get_layer_weight(conv)
            if original_weight is not None:
                dora_module = DoRAModule(original_weight, args.lightgu_r_min, args.lightgu_alpha_scale)
                self.dora_modules.append(dora_module)
            else:
                self.dora_modules.append(None)
        
        if hasattr(original_model, 'bns'):
            self.bns = original_model.bns
        if hasattr(original_model, 'lin'):
            self.lin = original_model.lin
    
    def _get_layer_weight(self, conv):
        """Extract weight matrix from convolution layer."""
        if hasattr(conv, 'lin') and hasattr(conv.lin, 'weight'):
            return conv.lin.weight.detach().clone()
        elif hasattr(conv, 'weight'):
            return conv.weight.detach().clone()
        elif hasattr(conv, 'nn') and hasattr(conv.nn[0], 'weight'):
            return conv.nn[0].weight.detach().clone()
        else:
            logger.warning(f"Cannot extract weight from layer: {type(conv)}")
            return None

    def _count_dora_params_for_rank(self, rank: int) -> int:
        """Sum DoRA params across all layers for a given rank."""
        total = 0
        for conv in self.convs:
            weight = self._get_layer_weight(conv)
            if weight is None:
                continue
            out_features, in_features = weight.shape
            total += out_features * rank + rank * in_features + 1
        return total
    
    def _apply_dora_weight(self, conv, layer_idx):
        """Apply DoRA-updated weights to convolution layer."""
        dora_module = self.dora_modules[layer_idx]
        if dora_module is None:
            return
        
        updated_weight = dora_module()
        
        if hasattr(conv, 'lin') and hasattr(conv.lin, 'weight'):
            conv.lin.weight.data = updated_weight
        elif hasattr(conv, 'weight'):
            conv.weight.data = updated_weight
        elif hasattr(conv, 'nn') and hasattr(conv.nn[0], 'weight'):
            conv.nn[0].weight.data = updated_weight
    
    def forward_to_layer(self, target_layer, x, edge_index):
        """Forward pass up to specified layer for layer-wise influence computation."""
        h = x
        for i in range(min(target_layer + 1, self.num_layers)):
            self._apply_dora_weight(self.convs[i], i)
            h = self.convs[i](h, edge_index)
            
            if i < self.num_layers - 1:
                if hasattr(self, 'bns') and i < len(self.bns):
                    h = self.bns[i](h)
                h = F.relu(h)
                if hasattr(self, 'dropout'):
                    h = F.dropout(h, p=self.dropout, training=self.training)
        
        return h
    
    def forward(self, x, edge_index):
        """Full forward pass with DoRA weight updates."""
        for i in range(self.num_layers):
            self._apply_dora_weight(self.convs[i], i)
        
        h = x
        for i in range(self.num_layers):
            h = self.convs[i](h, edge_index)
            
            if i < self.num_layers - 1:
                if hasattr(self, 'bns') and i < len(self.bns):
                    h = self.bns[i](h)
                h = F.relu(h)
                if hasattr(self, 'dropout'):
                    h = F.dropout(h, p=self.dropout, training=self.training)
        
        if hasattr(self, 'lin'):
            h = self.lin(h)
        
        return h


class LightGU:
    """
    LightGU unlearning method using adaptive DoRA rank assignment.
    
    Four-stage pipeline:
    1. K-hop extraction: Identify influence region around forget nodes
    2. Attribution energy: Measure layer-wise influence via representation difference
    3. Subspace construction: Initialize DoRA modules with adaptive ranks
    4. Coefficient update: Joint optimization of forget/retain losses
    """
    
    def __init__(self, args, device):
        self.args = args
        self.device = device
    
    def compute_k_hop_influence_region(self, forget_nodes, edge_index, num_nodes):
        """Extract k-hop neighborhood around forget nodes."""
        k_hop = min(self.args.lightgu_k_hop, 3)
        
        if forget_nodes.numel() == 0:
            return torch.tensor([], dtype=torch.long, device=self.device)
        
        influence_region, _, _, _ = k_hop_subgraph(
            node_idx=forget_nodes,
            num_hops=k_hop,
            edge_index=edge_index,
            relabel_nodes=False,
            num_nodes=num_nodes
        )
        
        return influence_region.to(self.device)
    
    def measure_layer_influence(self, model, data, forget_nodes, influence_region):
        """
        Measure layer-wise influence via representation difference.
        Compares activations on original vs masked graph for influence region.
        """
        model.eval()
        x, edge_index = data.x.to(self.device), data.edge_index.to(self.device)
        
        if forget_nodes.numel() > 0:
            node_mask = torch.ones(data.num_nodes, dtype=torch.bool, device=self.device)
            node_mask[forget_nodes] = False
            edge_mask = node_mask[edge_index[0]] & node_mask[edge_index[1]]
            edge_index_masked = edge_index[:, edge_mask]
        else:
            edge_index_masked = edge_index
        
        influence_scores = []
        
        with torch.no_grad():
            h_orig = x
            h_masked = x.clone()
            
            for layer_idx in range(len(model.convs)):
                h_orig = model.convs[layer_idx](h_orig, edge_index)
                h_masked = model.convs[layer_idx](h_masked, edge_index_masked)
                
                if layer_idx < len(model.convs) - 1:
                    if hasattr(model, 'bns') and layer_idx < len(model.bns):
                        bn_layer = model.bns[layer_idx]
                        h_orig = bn_layer(h_orig)
                        h_masked = bn_layer(h_masked)
                    
                    h_orig = F.relu(h_orig)
                    h_masked = F.relu(h_masked)
                    
                    if hasattr(model, 'dropout'):
                        p = model.dropout
                        h_orig = F.dropout(h_orig, p=p, training=model.training)
                        h_masked = F.dropout(h_masked, p=p, training=model.training)
                
                if influence_region.numel() > 0:
                    diff = h_orig[influence_region] - h_masked[influence_region]
                    diff_norm = torch.norm(diff, p='fro')
                    orig_norm = torch.norm(h_orig[influence_region], p='fro')
                    
                    if orig_norm > 1e-6:
                        influence_score = (diff_norm / orig_norm).item()
                    else:
                        influence_score = 0.0
                else:
                    influence_score = 0.0
                
                influence_scores.append(influence_score)
                logger.info(f"Layer {layer_idx}: Influence Score = {influence_score:.4f}")
        
        return influence_scores
    
    def adaptive_rank_assignment(self, influence_scores):
        """
        Assign DoRA ranks based on layer influence scores.
        High influence -> high rank, low influence -> low rank.
        """
        ranks = []
        
        for score in influence_scores:
            if score < self.args.lightgu_tau_low:
                rank = self.args.lightgu_r_min
            elif score > self.args.lightgu_tau_high:
                rank = self.args.lightgu_r_max
            else:
                ratio = (score - self.args.lightgu_tau_low) / (self.args.lightgu_tau_high - self.args.lightgu_tau_low)
                rank = int(self.args.lightgu_r_min + ratio * (self.args.lightgu_r_max - self.args.lightgu_r_min))
            
            ranks.append(rank)
            logger.info(f"Assigned rank {rank} for influence score {score:.4f}")
        
        return ranks
    
    def update_dora_ranks(self, lightgu_model, ranks):
        """Reinitialize DoRA modules with new rank values."""
        for i, rank in enumerate(ranks):
            if i < len(lightgu_model.dora_modules) and lightgu_model.dora_modules[i] is not None:
                dora_module = lightgu_model.dora_modules[i]
                out_features, in_features = dora_module.lora_A.shape[0], dora_module.lora_B.shape[1]
                
                dora_module.rank = rank
                dora_module.alpha_scale = self.args.lightgu_alpha_scale / rank
                dora_module.lora_A = nn.Parameter(torch.randn(out_features, rank, device=self.device) * 0.01)
                dora_module.lora_B = nn.Parameter(torch.randn(rank, in_features, device=self.device) * 0.01)
    
    def sample_training_data(self, data, forget_nodes, influence_region, remaining_nodes):
        """
        Sample training data for unlearning:
        - forget_set: Nodes to be forgotten
        - boundary_set: Direct neighbors of forget nodes
        - retain_set: Unaffected remaining nodes
        """
        forget_set = forget_nodes
        
        if forget_nodes.numel() > 0:
            edge_index = data.edge_index
            mask = torch.isin(edge_index[0], forget_nodes) | torch.isin(edge_index[1], forget_nodes)
            boundary_edges = edge_index[:, mask]
            
            all_boundary_candidates = torch.cat([boundary_edges[0], boundary_edges[1]]).unique()
            boundary_set = all_boundary_candidates[~torch.isin(all_boundary_candidates, forget_nodes)]
        else:
            boundary_set = torch.tensor([], dtype=torch.long, device=self.device)
        
        if remaining_nodes is not None and remaining_nodes.numel() > 0:
            retain_candidates = remaining_nodes[~torch.isin(remaining_nodes, influence_region)]
            retain_sample_size = min(len(retain_candidates), len(forget_nodes) * 3)
            if retain_sample_size > 0:
                indices = torch.randperm(len(retain_candidates), device=self.device)[:retain_sample_size]
                retain_set = retain_candidates[indices]
            else:
                retain_set = torch.tensor([], dtype=torch.long, device=self.device)
        else:
            retain_set = torch.tensor([], dtype=torch.long, device=self.device)
        
        return {
            'forget_set': forget_set,
            'boundary_set': boundary_set,
            'retain_set': retain_set
        }
    
    def compute_losses(self, model, data, sampled_data, original_model):
        """
        Compute unlearning losses:
        - forget_loss: Align forget node distribution with remaining nodes
        - retain_loss: Maintain performance on retained data
        - boundary_loss: Smooth transition at boundary nodes
        - reg_loss: Encourage sparse DoRA updates
        """
        x, edge_index = data.x, data.edge_index
        forget_set = sampled_data['forget_set']
        boundary_set = sampled_data['boundary_set']
        retain_set = sampled_data['retain_set']
        
        logits_all = model(x, edge_index)
        
        # Forget loss: make forget nodes similar to remaining nodes
        loss_forget = torch.tensor(0.0, device=self.device)
        if forget_set.numel() > 0 and retain_set.numel() > 0:
            probs_forget = F.softmax(logits_all[forget_set], dim=1)
            probs_retain = F.softmax(logits_all[retain_set], dim=1)
            
            retain_mean_probs = probs_retain.mean(dim=0, keepdim=True)
            distribution_alignment_loss = F.mse_loss(probs_forget, retain_mean_probs.expand_as(probs_forget))
            
            max_probs_forget, _ = torch.max(probs_forget, dim=1)
            max_probs_retain, _ = torch.max(probs_retain, dim=1)
            max_prob_alignment_loss = F.mse_loss(max_probs_forget.mean().unsqueeze(0), 
                                               max_probs_retain.mean().unsqueeze(0))
            
            entropy_forget = -torch.sum(probs_forget * torch.log(probs_forget + 1e-8), dim=1)
            entropy_retain = -torch.sum(probs_retain * torch.log(probs_retain + 1e-8), dim=1)
            entropy_alignment_loss = F.mse_loss(entropy_forget.mean().unsqueeze(0), 
                                              entropy_retain.mean().unsqueeze(0))
            
            if hasattr(data, 'y') and data.y is not None and forget_set.numel() > 0:
                true_labels = data.y[forget_set]
                if probs_forget.size(1) == true_labels.size(-1) or true_labels.dim() == 1:
                    if true_labels.dim() == 1:
                        true_labels = true_labels.long()
                        true_class_probs = probs_forget.gather(1, true_labels.unsqueeze(1)).squeeze()
                    else:
                        true_class_probs = (probs_forget * true_labels).sum(dim=1) / true_labels.sum(dim=1).clamp(min=1)
                    label_forget_loss = true_class_probs.mean()
                else:
                    label_forget_loss = torch.tensor(0.0, device=self.device)
            else:
                label_forget_loss = torch.tensor(0.0, device=self.device)
            
            loss_forget = (distribution_alignment_loss + 
                          max_prob_alignment_loss + 
                          entropy_alignment_loss + 
                          label_forget_loss)
        elif forget_set.numel() > 0:
            logits_forget = logits_all[forget_set]
            probs_forget = F.softmax(logits_forget, dim=1)
            entropy = -torch.sum(probs_forget * torch.log(probs_forget + 1e-8), dim=1)
            loss_forget = -entropy.mean()
        
        # Retain loss: maintain accuracy on retained nodes
        loss_retain = torch.tensor(0.0, device=self.device)
        if retain_set.numel() > 0 and hasattr(data, 'y') and data.y is not None:
            logits_retain = logits_all[retain_set]
            labels_retain = data.y[retain_set]
            if logits_retain.size(1) == labels_retain.size(-1) or labels_retain.dim() == 1:
                if labels_retain.dim() == 1:
                    loss_retain = F.cross_entropy(logits_retain, labels_retain.long())
                else:
                    loss_retain = F.binary_cross_entropy_with_logits(logits_retain, labels_retain.float())
        
        # Boundary loss: constrain large changes at boundary
        loss_boundary = torch.tensor(0.0, device=self.device)
        if boundary_set.numel() > 0:
            with torch.no_grad():
                original_output = original_model(x, edge_index)[boundary_set]
            current_output = logits_all[boundary_set]
            
            diff = current_output - original_output
            boundary_threshold = 1.0
            large_change_mask = torch.norm(diff, dim=1) > boundary_threshold
            
            if large_change_mask.any():
                loss_boundary = F.mse_loss(
                    current_output[large_change_mask], 
                    original_output[large_change_mask]
                )
        
        # Regularization loss: sparse DoRA updates
        loss_reg = torch.tensor(0.0, device=self.device)
        for dora_module in model.dora_modules:
            if dora_module is not None:
                loss_reg += torch.norm(dora_module.lora_A, p='fro') ** 2
                loss_reg += torch.norm(dora_module.lora_B, p='fro') ** 2
                loss_reg += (dora_module.delta_m ** 2).sum()
        
        # Combined loss
        total_loss = (self.args.lightgu_lambda_f * loss_forget + 
                     self.args.lightgu_lambda_r * loss_retain + 
                     self.args.lightgu_lambda_b * loss_boundary + 
                     self.args.lightgu_lambda_reg * loss_reg)
        
        loss_components = {
            'forget': loss_forget.item(),
            'retain': loss_retain.item(), 
            'boundary': loss_boundary.item(),
            'regularization': loss_reg.item(),
            'total': total_loss.item()
        }
        
        return total_loss, loss_components
    
    def unlearn(self, original_model, data, unlearned_data, num_classes, num_features,
                unlearn_nodes=None, unlearn_edges=None):
        """Main unlearning pipeline."""
        logger.info("Starting LightGU unlearning...")
        start_time = time.time()
        
        data = data.to(self.device)
        unlearned_data = unlearned_data.to(self.device)
        original_model = original_model.to(self.device)
        original_model.eval()
        
        for param in original_model.parameters():
            param.requires_grad = False
        
        if unlearn_nodes is not None:
            forget_nodes = unlearn_nodes.to(self.device)
        elif unlearn_edges is not None:
            forget_nodes = torch.unique(unlearn_edges.flatten()).to(self.device)
        else:
            raise ValueError("Must provide unlearn_nodes or unlearn_edges")
        
        # Phase 1: Influence region analysis
        logger.info("Phase 1: Computing influence region...")
        influence_region = self.compute_k_hop_influence_region(
            forget_nodes, data.edge_index, data.num_nodes
        )
        logger.info(f"Influence region: {len(influence_region)} nodes")
        
        # Phase 2: Layer-wise influence measurement
        logger.info("Phase 2: Measuring layer influence...")
        influence_scores = self.measure_layer_influence(
            original_model, data, forget_nodes, influence_region
        )
        ranks = self.adaptive_rank_assignment(influence_scores)
        
        # Phase 3: Initialize DoRA modules
        logger.info("Phase 3: Initializing LightGU model...")
        lightgu_model = LightGUGNNModel(
            original_model, forget_nodes, self.args.lightgu_k_hop, self.args
        ).to(self.device)
        self.update_dora_ranks(lightgu_model, ranks)
        
        # Phase 4: Data sampling
        remaining_nodes = torch.arange(data.num_nodes, device=self.device)
        remaining_nodes = remaining_nodes[~torch.isin(remaining_nodes, forget_nodes)]
        
        sampled_data = self.sample_training_data(
            data, forget_nodes, influence_region, remaining_nodes
        )
        logger.info(f"Sampled data - Forget: {len(sampled_data['forget_set'])}, "
                   f"Boundary: {len(sampled_data['boundary_set'])}, "
                   f"Retain: {len(sampled_data['retain_set'])}")
        
        # Phase 5: Optimization
        logger.info("Phase 5: Training...")
        
        optimizer_params = []
        for dora_module in lightgu_model.dora_modules:
            if dora_module is not None:
                optimizer_params.extend(dora_module.parameters())
        
        optimizer = Adam(optimizer_params, lr=self.args.lightgu_lr)
        
        for epoch in range(self.args.lightgu_epochs):
            lightgu_model.train()
            optimizer.zero_grad()
            
            total_loss, loss_components = self.compute_losses(
                lightgu_model, data, sampled_data, original_model
            )
            
            total_loss.backward()
            optimizer.step()
            
            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch [{epoch+1}/{self.args.lightgu_epochs}] "
                          f"Total={loss_components['total']:.4f} "
                          f"Forget={loss_components['forget']:.4f} "
                          f"Retain={loss_components['retain']:.4f}")
        
        unlearn_time = time.time() - start_time
        logger.info(f"LightGU completed in {unlearn_time:.2f}s")
        
        final_model = self.create_final_model(lightgu_model)
        return final_model, unlearn_time

    @staticmethod
    def count_adjusted_parameters(args, *, num_features, num_classes, trained_model=None):
        """Only DoRA (lora_A + lora_B + delta_m) parameters are tuned.

        Base model is frozen. The per-layer DoRA rank is adaptive; we report
        the upper bound (`lightgu_r_max`) which is the most informative number
        for cost analysis. The exact figure is fixed once runs finish.
        """
        from train import get_model as _get_model
        base = trained_model if trained_model is not None else _get_model(
            args.model, num_features, args.hidden_dim, num_classes, args
        )
        surrogate = LightGUGNNModel(base, forget_nodes=[], k_hop=int(args.lightgu_k_hop), args=args)
        rank_upper = int(getattr(args, 'lightgu_r_max', 1))
        module_params = surrogate._count_dora_params_for_rank(rank_upper)
        return ParameterBreakdown(
            'LightGU',
            base_params=count_model_parameters(base),
            module_params=module_params,
        )
    
    def create_final_model(self, lightgu_model):
        """Create wrapper for evaluation."""
        return FinalLightGUWrapper(lightgu_model)
