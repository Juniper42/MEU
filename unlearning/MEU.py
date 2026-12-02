import copy
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call
from torch.optim import Adam
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, SGConv
from torch_geometric.utils import negative_sampling

from logger import get_logger
from utils import ParameterBreakdown

logger = get_logger(__name__)


def _weight_key(conv):
    if hasattr(conv, 'lin') and isinstance(conv.lin, nn.Linear):
        return 'lin.weight'
    if hasattr(conv, 'nn') and isinstance(conv.nn, nn.Sequential) and isinstance(conv.nn[0], nn.Linear):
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


def _forward_gnn(model, x, edge_index, corrected_weights=None, weight_keys=None):
    if any(isinstance(conv, SGConv) for conv in model.convs):
        h = F.dropout(x, p=model.dropout, training=model.training)
    else:
        h = x

    preactivations = []
    for index, conv in enumerate(model.convs):
        if corrected_weights is None:
            h = conv(h, edge_index)
        else:
            h = functional_call(
                conv,
                {weight_keys[index]: corrected_weights[index]},
                (h, edge_index),
            )
        preactivations.append(h)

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

    def corrected_weight(self, original_weight):
        correction = self.basis @ self.coefficient
        return original_weight + self.attribution_scale * correction


class MEUGNNModel(nn.Module):
    def __init__(self, original_model, bases, attribution_scales):
        super().__init__()
        self.original_model = original_model
        self.input_dim = original_model.input_dim
        self.output_dim = original_model.output_dim
        self.weight_keys = [_weight_key(conv) for conv in original_model.convs]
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
                correction = aese.basis @ aese.coefficient
                merged_weight.copy_(source_weight + aese.attribution_scale * correction)
        for parameter in merged_model.parameters():
            parameter.requires_grad = True
        merged_model.eval()
        return merged_model


class MEU:
    def __init__(self, args, device):
        self.args = args
        self.device = device
        self.k_hop = args.meu_k_hop if args.meu_k_hop is not None else args.num_layers
        self.neighbor_sample_size = args.meu_neighbor_sample_size
        self.r_min = args.meu_r_min
        self.r_max = args.meu_r_max
        self.retain_batch_size = args.meu_retain_batch_size
        self.num_steps = args.meu_epochs
        self.learning_rate = args.meu_lr

    @staticmethod
    def _edge_codes(edge_index, num_nodes):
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
        affected_nodes = seed_nodes
        frontier = seed_nodes
        affected_codes = self._edge_codes(forget_edges, num_nodes)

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

        affected_codes = torch.unique(affected_codes)
        affected_edges = torch.stack([
            torch.div(affected_codes, num_nodes, rounding_mode='floor'),
            affected_codes % num_nodes,
        ])
        affected_nodes = torch.unique(torch.cat([affected_nodes, affected_edges.flatten()]))
        node_mapping = torch.full((num_nodes,), -1, dtype=torch.long, device=self.device)
        node_mapping[affected_nodes] = torch.arange(affected_nodes.numel(), device=self.device)

        affected = Data(
            x=data.x[affected_nodes],
            edge_index=node_mapping[affected_edges],
            num_nodes=affected_nodes.numel(),
        )
        if hasattr(data, 'y') and data.y is not None:
            affected.y = data.y[affected_nodes]
        affected.nodes = affected_nodes
        affected.global_edge_index = affected_edges
        affected.forget_nodes = node_mapping[forget_nodes]
        affected.forget_edges = node_mapping[forget_edges]
        logger.info(
            f"Affected subgraph: {affected.num_nodes} nodes, {affected.edge_index.size(1)} edges"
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
            original_model, affected.x, affected.edge_index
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
        maximum = energies.max()
        attribution_scales = energies / maximum if maximum > 0 else torch.zeros_like(energies)
        for parameter in original_model.parameters():
            parameter.requires_grad = False
            parameter.grad = None
        return proxy_matrices, energies, attribution_scales

    def build_model(self, original_model, proxy_matrices, attribution_scales):
        bases = []
        ranks = []
        for matrix, scale in zip(proxy_matrices, attribution_scales):
            rank = round(self.r_min + (self.r_max - self.r_min) * float(scale))
            rank = max(1, min(rank, matrix.size(0), matrix.size(1)))
            left_vectors, _, _ = torch.linalg.svd(matrix, full_matrices=False)
            bases.append(left_vectors[:, :rank].contiguous())
            ranks.append(rank)

        model = MEUGNNModel(original_model, bases, attribution_scales).to(self.device)
        self.ranks = ranks
        self.attribution_scales = [float(scale) for scale in attribution_scales]
        self.args._meu_actual_module_params = sum(
            aese.coefficient.numel() for aese in model.aeses
        )
        logger.info(f"AESE dimensions: {ranks}")
        logger.info(
            "Normalized attribution energy: "
            + ", ".join(f"{scale:.4f}" for scale in self.attribution_scales)
        )
        return model

    def _retain_pool(self, original_data, affected):
        if self.args.downstream_task == 'node':
            affected_mask = torch.zeros(
                original_data.num_nodes, dtype=torch.bool, device=self.device
            )
            affected_mask[affected.nodes] = True
            return torch.nonzero(~affected_mask, as_tuple=False).flatten()

        original_codes = self._edge_codes(original_data.edge_index, original_data.num_nodes)
        affected_codes = self._edge_codes(
            affected.global_edge_index, original_data.num_nodes
        )
        retain_mask = ~torch.isin(original_codes, affected_codes)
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

    def _retain_gradient_bases(self, model, retained_data, retained_samples):
        output = model(retained_data.x, retained_data.edge_index)
        if self.args.downstream_task == 'node':
            losses = self._node_loss(
                output[retained_samples], retained_data.y[retained_samples], reduction='none'
            )
        else:
            losses = self._link_loss(output, retained_samples, reduction='none')

        coefficients = model.coefficients()
        rows = [[] for _ in coefficients]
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
        retain_pool = self._retain_pool(original_data, affected)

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

    @staticmethod
    def count_adjusted_parameters(args, *, num_features, num_classes, trained_model=None):
        actual = getattr(args, '_meu_actual_module_params', None)
        if actual is not None:
            module_params = actual
        else:
            from train import get_model as _get_model
            base = trained_model if trained_model is not None else _get_model(
                args.model, num_features, args.hidden_dim, num_classes, args
            )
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
