import copy
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call
from torch.optim import Adam
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, GINConv, SGConv
from torch_geometric.utils import negative_sampling

from logger import get_logger
from utils import ParameterBreakdown

logger = get_logger(__name__)

VALID_MEU_ABLATIONS = (
    'none',
    'wo_aese',
    'wo_attr',
    'wo_orth_proj',
    'wo_sampling',
    'wo_subgraph',
    'random_basis',
)

DEFAULT_R_MAX_GRID = (8, 16, 24, 32)
DEFAULT_LR_GRID = (1e-4, 5e-4, 1e-3, 5e-3, 1e-2)


def _weight_key(conv):
    if (
        hasattr(conv, 'lin')
        and conv.lin is not None
        and hasattr(conv.lin, 'weight')
        and isinstance(conv.lin.weight, nn.Parameter)
    ):
        return 'lin.weight'
    if (
        hasattr(conv, 'lin_src')
        and conv.lin_src is not None
        and hasattr(conv.lin_src, 'weight')
        and isinstance(conv.lin_src.weight, nn.Parameter)
    ):
        return 'lin_src.weight'
    if (
        hasattr(conv, 'nn')
        and isinstance(conv.nn, nn.Sequential)
        and len(conv.nn) > 0
        and hasattr(conv.nn[0], 'weight')
        and isinstance(conv.nn[0].weight, nn.Parameter)
    ):
        return 'nn.0.weight'
    if hasattr(conv, 'weight') and isinstance(conv.weight, nn.Parameter):
        return 'weight'
    raise TypeError(f"Unsupported feature transformation: {type(conv).__name__}")


def _weight_from_key(conv, key):
    module = conv
    parts = key.split('.')
    for part in parts[:-1]:
        module = getattr(module, part)
    return getattr(module, parts[-1])


def _forward_gnn(model, x, edge_index, corrected_weights=None, weight_keys=None,
                 capture_preactivations=True):
    if any(isinstance(conv, SGConv) for conv in model.convs):
        h = F.dropout(x, p=model.dropout, training=model.training)
    else:
        h = x

    preactivations = []
    for index, conv in enumerate(model.convs):
        captured = []
        hook_handle = None
        if capture_preactivations and isinstance(conv, GINConv) and isinstance(conv.nn, nn.Sequential):
            # Sec. 4.2: For GIN, AESE is attached to the first linear layer of its MLP,
            # so preactivation z^(l) is the output of conv.nn[0].
            def _capture_first_linear(_module, _inputs, output):
                captured.append(output)

            hook_handle = conv.nn[0].register_forward_hook(_capture_first_linear)

        try:
            if corrected_weights is None:
                h = conv(h, edge_index)
            else:
                h = functional_call(
                    conv,
                    {weight_keys[index]: corrected_weights[index]},
                    (h, edge_index),
                )
        finally:
            if hook_handle is not None:
                hook_handle.remove()

        if capture_preactivations:
            preactivations.append(captured[0] if captured else h)

        if index < len(model.convs) - 1:
            if hasattr(model, 'bns') and index < len(model.bns):
                h = model.bns[index](h)
            if isinstance(conv, GATConv):
                h = F.elu(h)
            else:
                h = F.relu(h)
            if hasattr(model, 'dropout'):
                h = F.dropout(h, p=model.dropout, training=model.training)

    if hasattr(model, 'lin'):
        h = model.lin(h)
    return h, preactivations


class AESEModule(nn.Module):
    """Attribution-Energy Subspace Eraser attached to one GNN layer."""

    def __init__(self, original_weight, basis, attribution_scale):
        super().__init__()
        self.register_buffer('basis', basis.detach().clone())
        self.coefficient = nn.Parameter(
            torch.zeros(
                basis.size(1), original_weight.size(1),
                dtype=original_weight.dtype,
                device=original_weight.device,
            )
        )
        self.attribution_scale = float(attribution_scale)

    def merge_correction(self):
        return self.attribution_scale * (self.basis @ self.coefficient)

    def corrected_weight(self, original_weight):
        return original_weight + self.merge_correction()


class FullSpaceModule(nn.Module):
    """Full-space correction module for the `w/o AESE` ablation (Table VI)."""

    def __init__(self, original_weight):
        super().__init__()
        self.coefficient = nn.Parameter(
            torch.zeros_like(original_weight)
        )
        self.attribution_scale = 1.0

    def merge_correction(self):
        return self.coefficient

    def corrected_weight(self, original_weight):
        return original_weight + self.coefficient


class MEUGNNModel(nn.Module):
    def __init__(self, original_model, bases, attribution_scales, full_space=False):
        super().__init__()
        self.original_model = original_model
        self.input_dim = original_model.input_dim
        self.output_dim = original_model.output_dim
        self.full_space = full_space
        self.weight_keys = [_weight_key(conv) for conv in original_model.convs]
        if full_space:
            self.aeses = nn.ModuleList([
                FullSpaceModule(_weight_from_key(conv, key))
                for conv, key in zip(original_model.convs, self.weight_keys)
            ])
        else:
            self.aeses = nn.ModuleList([
                AESEModule(_weight_from_key(conv, key), basis, scale)
                for conv, key, basis, scale in zip(
                    original_model.convs, self.weight_keys, bases, attribution_scales
                )
            ])
        for parameter in self.original_model.parameters():
            parameter.requires_grad = False

    @property
    def convs(self):
        return self.original_model.convs

    def coefficients(self):
        return [aese.coefficient for aese in self.aeses]

    def corrected_weights(self):
        return [
            aese.corrected_weight(_weight_from_key(conv, key))
            for conv, key, aese in zip(self.convs, self.weight_keys, self.aeses)
        ]

    def forward(self, x, edge_index, return_preactivations=False):
        output, preactivations = _forward_gnn(
            self.original_model,
            x,
            edge_index,
            corrected_weights=self.corrected_weights(),
            weight_keys=self.weight_keys,
            capture_preactivations=return_preactivations,
        )
        if return_preactivations:
            return output, preactivations
        return output

    def merge_into_weights(self):
        merged_model = copy.deepcopy(self.original_model)
        with torch.no_grad():
            for original_conv, merged_conv, key, aese in zip(
                self.original_model.convs, merged_model.convs, self.weight_keys, self.aeses
            ):
                source_weight = _weight_from_key(original_conv, key)
                merged_weight = _weight_from_key(merged_conv, key)
                merged_weight.copy_(source_weight + aese.merge_correction())
        for parameter in merged_model.parameters():
            parameter.requires_grad = True
        merged_model.eval()
        return merged_model


class MEU:
    """Memory-Efficient Unlearning of Graph Neural Networks via Energy Subspace Projection."""

    def __init__(self, args, device):
        self.args = args
        self.device = device
        self.ablation = getattr(args, 'meu_ablation', 'none') or 'none'
        if self.ablation not in VALID_MEU_ABLATIONS:
            raise ValueError(
                f"Unsupported meu_ablation='{self.ablation}'. "
                f"Expected one of {VALID_MEU_ABLATIONS}."
            )
        self.k_hop = args.meu_k_hop if args.meu_k_hop is not None else args.num_layers
        self.neighbor_sample_size = (
            -1 if self.ablation == 'wo_sampling' else args.meu_neighbor_sample_size
        )
        self.r_min = args.meu_r_min
        self.r_max = args.meu_r_max
        self.retain_batch_size = args.meu_retain_batch_size
        self.retain_mini_batch_size = getattr(args, 'meu_retain_mini_batch_size', 32)
        if self.retain_mini_batch_size is None or self.retain_mini_batch_size <= 0:
            self.retain_mini_batch_size = self.retain_batch_size
        self.num_steps = args.meu_epochs
        self.learning_rate = args.meu_lr
        self.last_affected_stats = {}

    @staticmethod
    def _edge_codes(edge_index, num_nodes):
        if edge_index.size(1) == 0:
            return torch.empty(0, dtype=torch.long, device=edge_index.device)
        return edge_index[0] * num_nodes + edge_index[1]

    def _sample_neighbors(self, edge_index, frontier, num_nodes):
        candidates = edge_index[:, torch.isin(edge_index[1], frontier)]
        if candidates.size(1) == 0 or self.neighbor_sample_size < 0:
            return candidates

        permutation = torch.randperm(candidates.size(1), device=candidates.device)
        candidates = candidates[:, permutation]
        order = torch.argsort(candidates[1], stable=True)
        candidates = candidates[:, order]
        counts = torch.bincount(candidates[1], minlength=num_nodes)
        starts = torch.cumsum(counts, dim=0) - counts
        positions = torch.arange(candidates.size(1), device=candidates.device)
        positions = positions - torch.repeat_interleave(starts, counts)
        return candidates[:, positions < self.neighbor_sample_size]

    def _sample_receptive_field(self, data, seed_nodes, seed_edges=None):
        """Sample K-hop receptive field with S neighbors per frontier node (Eq. 2-3)."""
        edge_index = data.edge_index
        num_nodes = data.num_nodes

        seed_nodes = torch.unique(seed_nodes.to(self.device).long())
        affected_nodes = seed_nodes
        frontier = seed_nodes
        if seed_edges is not None and seed_edges.size(1) > 0:
            affected_codes = self._edge_codes(seed_edges.to(self.device).long(), num_nodes)
        else:
            affected_codes = torch.empty(0, dtype=torch.long, device=self.device)

        for _ in range(self.k_hop):
            if frontier.numel() == 0:
                break
            sampled_edges = self._sample_neighbors(edge_index, frontier, num_nodes)
            if sampled_edges.size(1) == 0:
                break
            affected_codes = torch.cat([
                affected_codes,
                self._edge_codes(sampled_edges, num_nodes),
            ])
            frontier = torch.unique(sampled_edges[0])
            affected_nodes = torch.unique(torch.cat([affected_nodes, sampled_edges.flatten()]))

        if affected_codes.numel() > 0:
            affected_codes = torch.unique(affected_codes)
            affected_edges = torch.stack([
                torch.div(affected_codes, num_nodes, rounding_mode='floor'),
                affected_codes % num_nodes,
            ])
            affected_nodes = torch.unique(torch.cat([affected_nodes, affected_edges.flatten()]))
        else:
            affected_edges = torch.empty((2, 0), dtype=torch.long, device=self.device)

        node_mapping = torch.full((num_nodes,), -1, dtype=torch.long, device=self.device)
        node_mapping[affected_nodes] = torch.arange(affected_nodes.numel(), device=self.device)

        local_edge_index = (
            node_mapping[affected_edges]
            if affected_edges.size(1) > 0
            else torch.empty((2, 0), dtype=torch.long, device=self.device)
        )
        subgraph = Data(
            x=data.x[affected_nodes],
            edge_index=local_edge_index,
            num_nodes=affected_nodes.numel(),
        )
        if hasattr(data, 'y') and data.y is not None:
            subgraph.y = data.y[affected_nodes]
        subgraph.nodes = affected_nodes
        subgraph.global_edge_index = affected_edges
        return subgraph, node_mapping

    def sample_affected_subgraph(self, data, unlearn_nodes=None, unlearn_edges=None):
        data = data.to(self.device)
        edge_index = data.edge_index
        num_nodes = data.num_nodes

        if unlearn_nodes is not None:
            forget_nodes = torch.unique(unlearn_nodes.to(self.device).long())
        else:
            forget_nodes = torch.empty(0, dtype=torch.long, device=self.device)

        if unlearn_edges is not None:
            forget_edges = unlearn_edges.to(self.device).long()
        elif forget_nodes.numel() > 0:
            incident = torch.isin(edge_index[0], forget_nodes) | torch.isin(edge_index[1], forget_nodes)
            forget_edges = edge_index[:, incident]
        else:
            raise ValueError("An unlearning request must contain nodes or edges")

        seed_nodes = torch.unique(torch.cat([forget_nodes, forget_edges.flatten()]))
        if seed_nodes.numel() == 0:
            raise ValueError("The unlearning request is empty")

        if self.ablation == 'wo_subgraph':
            # Table VI (w/o Subgraph): compute directly on the full graph.
            affected = Data(
                x=data.x,
                edge_index=data.edge_index,
                num_nodes=num_nodes,
            )
            if hasattr(data, 'y') and data.y is not None:
                affected.y = data.y
            affected.nodes = torch.arange(num_nodes, dtype=torch.long, device=self.device)
            affected.global_edge_index = data.edge_index
            affected.forget_nodes = forget_nodes
            affected.forget_edges = forget_edges
            affected.global_forget_nodes = forget_nodes
            affected.global_forget_edges = forget_edges
        else:
            affected, node_mapping = self._sample_receptive_field(
                data, seed_nodes, seed_edges=forget_edges
            )
            affected.forget_nodes = node_mapping[forget_nodes]
            affected.forget_edges = (
                node_mapping[forget_edges]
                if forget_edges.size(1) > 0
                else torch.empty((2, 0), dtype=torch.long, device=self.device)
            )
            affected.global_forget_nodes = forget_nodes
            affected.global_forget_edges = forget_edges

        affected.node_ratio = float(affected.num_nodes) / max(1, int(num_nodes))
        affected.edge_ratio = float(affected.edge_index.size(1)) / max(1, int(edge_index.size(1)))
        self.last_affected_stats = {
            'affected_nodes': int(affected.num_nodes),
            'affected_edges': int(affected.edge_index.size(1)),
            'affected_node_ratio': affected.node_ratio,
            'affected_edge_ratio': affected.edge_ratio,
        }
        logger.info(
            f"Affected subgraph ({self.ablation}): "
            f"{affected.num_nodes}/{num_nodes} nodes ({affected.node_ratio * 100:.2f}%), "
            f"{affected.edge_index.size(1)}/{edge_index.size(1)} edges ({affected.edge_ratio * 100:.2f}%)"
        )
        return affected

    def _link_loss(self, embeddings, edges, reduction='mean'):
        if edges.size(1) == 0:
            return embeddings.sum() * 0.0
        scores = (embeddings[edges[0]] * embeddings[edges[1]]).sum(dim=1)
        labels = torch.ones_like(scores)
        return F.binary_cross_entropy_with_logits(scores, labels, reduction=reduction)

    def _node_loss(self, logits, labels, reduction='mean'):
        if labels.ndim == 2:
            loss = F.binary_cross_entropy_with_logits(logits, labels.float(), reduction='none')
            loss = loss.mean(dim=1)
        else:
            loss = F.cross_entropy(logits, labels.long(), reduction='none')
        if reduction == 'sum':
            return loss.sum()
        if reduction == 'mean':
            return loss.mean()
        return loss

    def _affected_loss(self, output, affected):
        if self.args.downstream_task == 'node':
            return self._node_loss(output, affected.y, reduction='sum')

        positive_edges = affected.edge_index
        if positive_edges.size(1) == 0:
            return output.sum() * 0.0
        negative_edges = negative_sampling(
            positive_edges,
            num_nodes=affected.num_nodes,
            num_neg_samples=positive_edges.size(1),
        )
        edges = torch.cat([positive_edges, negative_edges], dim=1)
        labels = torch.cat([
            torch.ones(positive_edges.size(1), device=self.device),
            torch.zeros(negative_edges.size(1), device=self.device),
        ])
        scores = (output[edges[0]] * output[edges[1]]).sum(dim=1)
        return F.binary_cross_entropy_with_logits(scores, labels, reduction='sum')

    def compute_attribution_energy(self, original_model, affected):
        original_model = original_model.to(self.device)
        original_model.eval()
        for parameter in original_model.parameters():
            parameter.requires_grad = True

        output, preactivations = _forward_gnn(
            original_model, affected.x, affected.edge_index, capture_preactivations=True
        )
        loss = self._affected_loss(output, affected)
        gradients = torch.autograd.grad(loss, preactivations, allow_unused=True)

        proxy_matrices = []
        energies = []
        for gradient, preactivation in zip(gradients, preactivations):
            if gradient is None:
                gradient = torch.zeros_like(preactivation)
            matrix = gradient.detach().transpose(0, 1).contiguous()
            proxy_matrices.append(matrix)
            energies.append(matrix.square().sum())

        energies = torch.stack(energies)
        if self.ablation == 'wo_attr':
            # Table VI (w/o Attr.): uniform eta^(l) = 0.5 across all layers.
            attribution_scales = torch.full_like(energies, 0.5)
        else:
            maximum = energies.max()
            attribution_scales = energies / maximum if maximum > 0 else torch.zeros_like(energies)
        for parameter in original_model.parameters():
            parameter.requires_grad = False
            parameter.grad = None
        return proxy_matrices, energies, attribution_scales

    def build_model(self, original_model, proxy_matrices, attribution_scales):
        if self.ablation == 'wo_aese':
            # Table VI (w/o AESE): full-space correction on {W^(l)}.
            model = MEUGNNModel(
                original_model, bases=None, attribution_scales=None, full_space=True
            ).to(self.device)
            self.ranks = [aese.coefficient.size(0) for aese in model.aeses]
            self.attribution_scales = [1.0 for _ in model.aeses]
            self.args._meu_actual_module_params = sum(
                aese.coefficient.numel() for aese in model.aeses
            )
            self.args._meu_full_space = True
            logger.info(f"Full-space correction dimensions (w/o AESE): {self.ranks}")
            return model

        bases = []
        ranks = []
        for matrix, scale in zip(proxy_matrices, attribution_scales):
            rank = round(self.r_min + (self.r_max - self.r_min) * float(scale))
            rank = max(1, min(rank, matrix.size(0), matrix.size(1)))
            if self.ablation == 'random_basis':
                # Table VI (random basis): random orthonormal basis of the same dimension.
                random_matrix = torch.randn(
                    (matrix.size(0), rank), dtype=matrix.dtype, device=matrix.device
                )
                basis, _ = torch.linalg.qr(random_matrix, mode='reduced')
                bases.append(basis[:, :rank].contiguous())
            else:
                left_vectors, _, _ = torch.linalg.svd(matrix, full_matrices=False)
                bases.append(left_vectors[:, :rank].contiguous())
            ranks.append(rank)

        model = MEUGNNModel(
            original_model, bases, attribution_scales, full_space=False
        ).to(self.device)
        self.ranks = ranks
        self.attribution_scales = [float(scale) for scale in attribution_scales]
        self.args._meu_actual_module_params = sum(
            aese.coefficient.numel() for aese in model.aeses
        )
        self.args._meu_full_space = False
        logger.info(f"AESE dimensions ({self.ablation}): {ranks}")
        logger.info(
            "Normalized attribution energy: "
            + ", ".join(f"{scale:.4f}" for scale in self.attribution_scales)
        )
        return model

    def _retain_pool(self, original_data, affected):
        if self.args.downstream_task == 'node':
            excluded_mask = torch.zeros(
                original_data.num_nodes, dtype=torch.bool, device=self.device
            )
            if self.ablation == 'wo_subgraph':
                excluded_mask[affected.global_forget_nodes] = True
            else:
                excluded_mask[affected.nodes] = True
            return torch.nonzero(~excluded_mask, as_tuple=False).flatten()

        original_codes = self._edge_codes(original_data.edge_index, original_data.num_nodes)
        if self.ablation == 'wo_subgraph':
            excluded_codes = self._edge_codes(
                affected.global_forget_edges, original_data.num_nodes
            )
        else:
            excluded_codes = self._edge_codes(
                affected.global_edge_index, original_data.num_nodes
            )
        retain_mask = ~torch.isin(original_codes, excluded_codes)
        return original_data.edge_index[:, retain_mask]

    def _sample_retain(self, retain_pool):
        if self.args.downstream_task == 'node':
            sample_count = retain_pool.numel()
        else:
            sample_count = retain_pool.size(1)
        if sample_count == 0:
            return retain_pool

        sample_size = min(self.retain_batch_size, sample_count)
        indices = torch.randperm(sample_count, device=self.device)[:sample_size]
        if self.args.downstream_task == 'node':
            return retain_pool[indices]
        return retain_pool[:, indices]

    def _sample_retain_subgraph(self, retained_data, batch_samples):
        """Sample K-hop, S-neighbor receptive field for retained samples (Sec. 4.2)."""
        if self.ablation == 'wo_subgraph':
            return retained_data, batch_samples

        if self.args.downstream_task == 'node':
            seed_nodes = torch.unique(batch_samples)
            retain_sub, node_mapping = self._sample_receptive_field(
                retained_data, seed_nodes, seed_edges=None
            )
            local_samples = node_mapping[batch_samples]
        else:
            seed_nodes = torch.unique(batch_samples.flatten())
            retain_sub, node_mapping = self._sample_receptive_field(
                retained_data, seed_nodes, seed_edges=batch_samples
            )
            local_samples = node_mapping[batch_samples]
        return retain_sub, local_samples

    def _retain_gradient_bases(self, model, retained_data, retained_samples):
        """Compute per-sample retain gradients in mini-batches on sampled receptive fields."""
        coefficients = model.coefficients()
        rows = [[] for _ in coefficients]

        total_samples = (
            retained_samples.numel()
            if self.args.downstream_task == 'node'
            else retained_samples.size(1)
        )
        if total_samples == 0:
            return [None] * len(coefficients)

        chunk_size = max(1, min(self.retain_mini_batch_size, total_samples))
        for start in range(0, total_samples, chunk_size):
            end = min(start + chunk_size, total_samples)
            if self.args.downstream_task == 'node':
                batch_samples = retained_samples[start:end]
            else:
                batch_samples = retained_samples[:, start:end]

            sub_data, local_samples = self._sample_retain_subgraph(
                retained_data, batch_samples
            )
            output = model(sub_data.x, sub_data.edge_index)
            if self.args.downstream_task == 'node':
                losses = self._node_loss(
                    output[local_samples], sub_data.y[local_samples], reduction='none'
                )
            else:
                losses = self._link_loss(output, local_samples, reduction='none')

            for index in range(len(losses)):
                gradients = torch.autograd.grad(
                    losses[index],
                    coefficients,
                    retain_graph=index < len(losses) - 1,
                    allow_unused=True,
                )
                for layer_index, (gradient, coefficient) in enumerate(zip(gradients, coefficients)):
                    if gradient is None:
                        gradient = torch.zeros_like(coefficient)
                    rows[layer_index].append(gradient.detach().reshape(-1, coefficient.size(1)))

        bases = []
        for layer_rows in rows:
            if not layer_rows:
                bases.append(None)
                continue
            retain_matrix = torch.cat(layer_rows, dim=0)
            _, _, right_vectors = torch.linalg.svd(retain_matrix, full_matrices=False)
            retain_size = min(self.r_min, right_vectors.size(0))
            bases.append(right_vectors[:retain_size].contiguous())
        return bases

    @staticmethod
    def _projected_adam_step(optimizer, coefficients, retain_bases):
        with torch.no_grad():
            for parameter, retain_basis in zip(coefficients, retain_bases):
                if parameter.grad is None:
                    continue
                group = optimizer.param_groups[0]
                beta1, beta2 = group['betas']
                state = optimizer.state[parameter]
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(parameter)
                    state['exp_avg_sq'] = torch.zeros_like(parameter)

                state['step'] += 1
                exp_avg = state['exp_avg']
                exp_avg_sq = state['exp_avg_sq']
                exp_avg.mul_(beta1).add_(parameter.grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(
                    parameter.grad, parameter.grad, value=1.0 - beta2
                )
                bias_correction1 = 1.0 - beta1 ** state['step']
                bias_correction2 = 1.0 - beta2 ** state['step']
                update = (group['lr'] / bias_correction1) * exp_avg / (
                    exp_avg_sq.sqrt() / (bias_correction2 ** 0.5) + group['eps']
                )
                if retain_basis is not None:
                    update = update - (update @ retain_basis.T) @ retain_basis
                parameter.add_(-update)

    def optimize(self, model, original_data, retained_data, affected):
        original_data = original_data.to(self.device)
        retained_data = retained_data.to(self.device)
        coefficients = model.coefficients()
        optimizer = Adam(coefficients, lr=self.learning_rate)
        retain_pool = (
            None
            if self.ablation == 'wo_orth_proj'
            else self._retain_pool(original_data, affected)
        )

        for step in range(self.num_steps):
            model.train()
            model.original_model.eval()
            optimizer.zero_grad(set_to_none=True)
            output = model(affected.x, affected.edge_index)
            if self.args.downstream_task == 'node':
                task_loss = self._node_loss(
                    output[affected.forget_nodes], affected.y[affected.forget_nodes]
                )
            else:
                task_loss = self._link_loss(output, affected.forget_edges)
            unlearning_loss = -task_loss
            unlearning_loss.backward()

            if self.ablation == 'wo_orth_proj':
                retain_bases = [None] * len(coefficients)
            else:
                model.eval()
                retained_samples = self._sample_retain(retain_pool)
                if retained_samples.numel() > 0:
                    retain_bases = self._retain_gradient_bases(
                        model, retained_data, retained_samples
                    )
                else:
                    retain_bases = [None] * len(coefficients)
            self._projected_adam_step(optimizer, coefficients, retain_bases)

            if step == 0 or (step + 1) % 10 == 0:
                logger.info(
                    f"MEU step [{step + 1}/{self.num_steps}] "
                    f"unlearning loss={unlearning_loss.item():.6f}"
                )
        return model, optimizer

    def create_final_model(self, model):
        return model.merge_into_weights()

    def unlearn(self, original_model, data, num_classes, num_features,
                unlearn_nodes=None, unlearn_edges=None, original_data=None):
        start_time = time.time()
        if original_data is None:
            original_data = data
        affected = self.sample_affected_subgraph(original_data, unlearn_nodes, unlearn_edges)
        proxy_matrices, _, attribution_scales = self.compute_attribution_energy(
            original_model, affected
        )
        model = self.build_model(original_model, proxy_matrices, attribution_scales)
        model, _ = self.optimize(model, original_data, data, affected)
        final_model = self.create_final_model(model)
        unlearn_time = time.time() - start_time
        logger.info(f"MEU completed in {unlearn_time:.4f}s")
        return final_model, unlearn_time

    @classmethod
    def tune_hyperparameters(
        cls,
        args,
        original_model,
        original_data,
        retained_data,
        device,
        unlearn_nodes=None,
        remaining_nodes=None,
        unlearn_edges=None,
        remaining_edges=None,
        r_max_grid=DEFAULT_R_MAX_GRID,
        lr_grid=DEFAULT_LR_GRID,
        max_f1_drop=0.01,
    ):
        """Select (r_max, lr) on the validation split per Sec. 5.1.7.

        Minimizes validation MI-AUC subject to retained validation Macro-F1
        dropping by at most `max_f1_drop` (1%) relative to the original model.
        """
        from evaluate import build_link_evaluation_samples, evaluate_model

        val_edges, val_labels = (None, None)
        if args.downstream_task == 'link':
            val_edges, val_labels = build_link_evaluation_samples(
                retained_data, test_ratio=getattr(args, 'test_size', 0.2), seed=args.seed + 10007
            )

        baseline_val = evaluate_model(
            original_model,
            retained_data,
            args,
            device,
            unlearn_nodes=unlearn_nodes,
            remaining_nodes=remaining_nodes,
            unlearn_edges=unlearn_edges,
            remaining_edges=remaining_edges,
            split='val',
            eval_edges=val_edges,
            eval_labels=val_labels,
        )
        baseline_f1 = baseline_val['macro_f1']
        min_allowed_f1 = baseline_f1 - max_f1_drop
        logger.info(
            f"MEU validation tuning baseline Macro-F1={baseline_f1:.4f}, "
            f"min allowed={min_allowed_f1:.4f}"
        )

        # Reuse affected subgraph and attribution energy across the grid.
        base_runner = cls(args, device)
        affected = base_runner.sample_affected_subgraph(
            original_data, unlearn_nodes, unlearn_edges
        )
        proxy_matrices, _, attribution_scales = base_runner.compute_attribution_energy(
            original_model, affected
        )

        records = []
        feasible = []
        for r_max in r_max_grid:
            for lr in lr_grid:
                trial_args = copy.deepcopy(args)
                trial_args.meu_r_max = int(r_max)
                trial_args.meu_lr = float(lr)
                runner = cls(trial_args, device)
                candidate_model = runner.build_model(
                    copy.deepcopy(original_model), proxy_matrices, attribution_scales
                )
                candidate_model, _ = runner.optimize(
                    candidate_model, original_data, retained_data, affected
                )
                merged_model = runner.create_final_model(candidate_model)
                val_metrics = evaluate_model(
                    merged_model,
                    retained_data,
                    trial_args,
                    device,
                    unlearn_nodes=unlearn_nodes,
                    remaining_nodes=remaining_nodes,
                    unlearn_edges=unlearn_edges,
                    remaining_edges=remaining_edges,
                    split='val',
                    eval_edges=val_edges,
                    eval_labels=val_labels,
                )
                record = {
                    'r_max': int(r_max),
                    'lr': float(lr),
                    'val_macro_f1': float(val_metrics['macro_f1']),
                    'val_mi_auc': float(val_metrics['mi_auc']),
                    'feasible': val_metrics['macro_f1'] >= min_allowed_f1,
                }
                records.append(record)
                if record['feasible']:
                    feasible.append(record)
                logger.info(
                    f"  [r_max={r_max}, lr={lr}] val Macro-F1={record['val_macro_f1']:.4f}, "
                    f"val MI-AUC={record['val_mi_auc']:.4f}, feasible={record['feasible']}"
                )

        if feasible:
            best = min(feasible, key=lambda rec: (rec['val_mi_auc'], -rec['val_macro_f1']))
        else:
            logger.warning(
                "No (r_max, lr) candidate met the 1% Macro-F1 drop constraint; "
                "falling back to highest validation Macro-F1."
            )
            best = min(records, key=lambda rec: (-rec['val_macro_f1'], rec['val_mi_auc']))

        logger.info(
            f"Selected MEU hyperparameters: r_max={best['r_max']}, lr={best['lr']} "
            f"(val Macro-F1={best['val_macro_f1']:.4f}, val MI-AUC={best['val_mi_auc']:.4f})"
        )
        return best['r_max'], best['lr'], records

    @staticmethod
    def count_adjusted_parameters(args, *, num_features, num_classes, trained_model=None):
        actual = getattr(args, '_meu_actual_module_params', None)
        full_space = getattr(args, '_meu_full_space', False) or (
            getattr(args, 'meu_ablation', 'none') == 'wo_aese'
        )
        if actual is not None:
            if full_space:
                return ParameterBreakdown('MEU', base_params=actual, module_params=0)
            return ParameterBreakdown('MEU', base_params=0, module_params=actual)

        from train import get_model as _get_model
        base = trained_model if trained_model is not None else _get_model(
            args.model, num_features, args.hidden_dim, num_classes, args
        )
        if full_space:
            base_params = sum(
                _weight_from_key(conv, _weight_key(conv)).numel()
                for conv in base.convs
            )
            return ParameterBreakdown('MEU', base_params=base_params, module_params=0)

        module_params = 0
        for conv in base.convs:
            weight = _weight_from_key(conv, _weight_key(conv))
            rank = min(args.meu_r_max, weight.size(0))
            module_params += rank * weight.size(1)
        return ParameterBreakdown(
            'MEU',
            base_params=0,
            module_params=module_params,
        )
