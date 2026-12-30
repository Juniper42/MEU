import copy
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.utils import add_self_loops, negative_sampling, to_undirected

from logger import get_logger
from train import get_model
from utils import ParameterBreakdown, count_model_parameters

logger = get_logger(__name__)


class LowRankGraphAdapter(nn.Module):
    """Low-rank adapter X_c + A @ B used in TCGU's Transfer stage."""

    def __init__(self, num_condensed_nodes, num_features, rank):
        super().__init__()
        self.num_condensed_nodes = int(num_condensed_nodes)
        self.num_features = int(num_features)
        self.rank = max(1, min(int(rank), self.num_condensed_nodes, self.num_features))
        self.lora_a = nn.Parameter(torch.randn(self.num_condensed_nodes, self.rank) * 0.01)
        self.lora_b = nn.Parameter(torch.zeros(self.rank, self.num_features))

    def forward(self, base_features):
        return base_features + self.lora_a @ self.lora_b

    def num_parameters(self):
        return self.lora_a.numel() + self.lora_b.numel()


class TCGU:
    """TCGU: Data-Centric Graph Unlearning Based on Transferable Condensation.

    Follows the pipeline described in Li et al. (IEEE TKDE 2026) and Sec. 5.1.2 / 5.4:
      - One-time pre-condensation (before deployment, cached, excluded from request Load):
        condenses the training graph G into a compact graph G_c via feature and logit alignment.
      - Stage 1 (Transfer): adapts the condensed graph with low-rank updates (A @ B)
        to reflect the unlearning request.
      - Stage 2 (Retrain): retrains a fresh GNN backbone on the adapted condensed graph.
    """

    def __init__(self, args, device):
        self.args = args
        self.device = device
        self.condensed_nodes = int(getattr(args, 'tcgu_condensed_nodes', 930))
        self.rank = int(getattr(args, 'tcgu_rank', 32))
        self.knn_k = int(getattr(args, 'tcgu_knn_k', 10))
        self.cond_epochs = int(getattr(args, 'tcgu_cond_epochs', 30))
        self.cond_lr = float(getattr(args, 'tcgu_cond_lr', 0.01))
        self.transfer_epochs = int(getattr(args, 'tcgu_transfer_epochs', 30))
        self.transfer_lr = float(getattr(args, 'tcgu_transfer_lr', 0.01))
        self.retrain_epochs = int(getattr(args, 'tcgu_retrain_epochs', 100))
        self.retrain_lr = float(getattr(args, 'tcgu_retrain_lr', args.lr))
        self.forget_weight = float(getattr(args, 'tcgu_forget_weight', 0.1))
        self.reg_weight = float(getattr(args, 'tcgu_reg_weight', 1e-3))

    def _cache_path(self, num_nodes):
        n_c = min(self.condensed_nodes, num_nodes)
        filename = (
            f"tcgu_condensed_{self.args.dataset}_{self.args.model}_"
            f"{self.args.downstream_task}_L{self.args.num_layers}_"
            f"N{n_c}_seed{self.args.seed}.pt"
        )
        return os.path.join(self.args.cache_dir, filename)

    @staticmethod
    def _build_knn_edges(features, k):
        num_nodes = features.size(0)
        k = max(1, min(int(k), num_nodes - 1)) if num_nodes > 1 else 0
        if k == 0:
            edge_index = torch.empty((2, 0), dtype=torch.long, device=features.device)
            edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)
            return edge_index

        norm_x = F.normalize(features.detach(), p=2, dim=1)
        sim = norm_x @ norm_x.T
        sim.fill_diagonal_(-float('inf'))
        _, topk_idx = torch.topk(sim, k=k, dim=1)
        src = torch.arange(num_nodes, device=features.device).unsqueeze(1).expand_as(topk_idx)
        edge_index = torch.stack([src.reshape(-1), topk_idx.reshape(-1)], dim=0)
        edge_index = to_undirected(edge_index, num_nodes=num_nodes)
        edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)
        return edge_index

    def _extract_teacher_stats(self, teacher_model, data, sample_nodes=None):
        teacher_model.eval()
        with torch.no_grad():
            if sample_nodes is not None and sample_nodes.numel() > 0:
                x_ref = data.x[sample_nodes]
            else:
                x_ref = data.x
            feat_mean = x_ref.mean(dim=0)
            feat_std = x_ref.std(dim=0).clamp_min(1e-6)

            full_out = teacher_model(data.x, data.edge_index)
            if sample_nodes is not None and sample_nodes.numel() > 0:
                out_ref = full_out[sample_nodes]
            else:
                out_ref = full_out
            out_mean = out_ref.mean(dim=0)
            out_std = out_ref.std(dim=0).clamp_min(1e-6)
        return feat_mean, feat_std, out_mean, out_std

    def precondense(self, teacher_model, original_data, use_cache=True):
        """One-time pre-condensation before deployment (excluded from request Load)."""
        cache_path = self._cache_path(original_data.num_nodes)
        if use_cache and os.path.exists(cache_path):
            condensed = torch.load(cache_path, map_location=self.device, weights_only=False)
            logger.info(
                f"Loaded pre-condensed TCGU graph from {cache_path} "
                f"({condensed.num_nodes} nodes, {condensed.edge_index.size(1)} edges)"
            )
            return condensed

        start = time.time()
        data = original_data.to(self.device)
        teacher = copy.deepcopy(teacher_model).to(self.device)
        teacher.eval()
        for parameter in teacher.parameters():
            parameter.requires_grad = False

        if hasattr(data, 'train_mask') and data.train_mask is not None and data.train_mask.any():
            pool = torch.nonzero(data.train_mask, as_tuple=False).flatten()
        else:
            pool = torch.arange(data.num_nodes, device=self.device)

        n_c = max(16, min(self.condensed_nodes, pool.numel()))
        generator = torch.Generator(device='cpu').manual_seed(self.args.seed)
        perm = torch.randperm(pool.numel(), generator=generator)[:n_c].to(self.device)
        seed_nodes = pool[perm]

        x_init = data.x[seed_nodes].detach().clone()
        edge_index_c = self._build_knn_edges(x_init, self.knn_k)
        y_c = data.y[seed_nodes].detach().clone() if (hasattr(data, 'y') and data.y is not None) else None

        feat_mean, feat_std, out_mean, out_std = self._extract_teacher_stats(teacher, data, pool)

        x_param = nn.Parameter(x_init)
        optimizer = torch.optim.Adam([x_param], lr=self.cond_lr)
        for _ in range(self.cond_epochs):
            optimizer.zero_grad(set_to_none=True)
            out_c = teacher(x_param, edge_index_c)
            loss_feat = (
                F.mse_loss(x_param.mean(dim=0), feat_mean)
                + F.mse_loss(x_param.std(dim=0), feat_std)
            )
            loss_logit = (
                F.mse_loss(out_c.mean(dim=0), out_mean)
                + F.mse_loss(out_c.std(dim=0), out_std)
            )
            loss = loss_feat + loss_logit
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            x_condensed = x_param.detach().clone()
            edge_index_c = self._build_knn_edges(x_condensed, self.knn_k)
            teacher_logits_c = teacher(x_condensed, edge_index_c).detach().clone()

        condensed = Data(
            x=x_condensed,
            edge_index=edge_index_c,
            num_nodes=n_c,
        )
        if y_c is not None:
            condensed.y = y_c
        condensed.teacher_logits = teacher_logits_c

        if use_cache:
            os.makedirs(os.path.dirname(cache_path) or '.', exist_ok=True)
            torch.save(condensed.cpu(), cache_path)
            condensed = condensed.to(self.device)
        elapsed = time.time() - start
        logger.info(
            f"TCGU pre-condensation completed in {elapsed:.2f}s "
            f"({condensed.num_nodes} nodes, {condensed.edge_index.size(1)} edges)"
        )
        return condensed

    def transfer(self, teacher_model, condensed_data, retained_data,
                 unlearn_nodes=None, unlearn_edges=None):
        """Stage 1 (Transfer): Low-rank adaptation of the condensed graph."""
        condensed_data = condensed_data.to(self.device)
        retained_data = retained_data.to(self.device)
        teacher = copy.deepcopy(teacher_model).to(self.device)
        teacher.eval()
        for parameter in teacher.parameters():
            parameter.requires_grad = False

        adapter = LowRankGraphAdapter(
            condensed_data.num_nodes, condensed_data.x.size(1), self.rank
        ).to(self.device)
        self.args._tcgu_actual_module_params = adapter.num_parameters()

        # Compute retained-side and forget-side target statistics from the teacher.
        with torch.no_grad():
            out_retained = teacher(retained_data.x, retained_data.edge_index)
            if unlearn_nodes is not None and unlearn_nodes.numel() > 0:
                forget_nodes = torch.unique(unlearn_nodes.to(self.device).long())
            elif unlearn_edges is not None and unlearn_edges.size(1) > 0:
                forget_nodes = torch.unique(unlearn_edges.to(self.device).long().flatten())
            else:
                forget_nodes = torch.empty(0, dtype=torch.long, device=self.device)

            retain_mask = torch.ones(retained_data.num_nodes, dtype=torch.bool, device=self.device)
            if forget_nodes.numel() > 0:
                retain_mask[forget_nodes] = False
            retain_nodes = torch.nonzero(retain_mask, as_tuple=False).flatten()
            if retain_nodes.numel() == 0:
                retain_nodes = torch.arange(retained_data.num_nodes, device=self.device)

            target_feat_mean = retained_data.x[retain_nodes].mean(dim=0)
            target_feat_std = retained_data.x[retain_nodes].std(dim=0).clamp_min(1e-6)
            target_out_mean = out_retained[retain_nodes].mean(dim=0)
            target_out_std = out_retained[retain_nodes].std(dim=0).clamp_min(1e-6)
            forget_out_mean = (
                out_retained[forget_nodes].mean(dim=0) if forget_nodes.numel() > 0 else None
            )

        optimizer = torch.optim.Adam(adapter.parameters(), lr=self.transfer_lr)
        base_x = condensed_data.x.detach()
        edge_index_c = condensed_data.edge_index

        for _ in range(self.transfer_epochs):
            optimizer.zero_grad(set_to_none=True)
            adapted_x = adapter(base_x)
            out_c = teacher(adapted_x, edge_index_c)

            loss_retain = (
                F.mse_loss(adapted_x.mean(dim=0), target_feat_mean)
                + F.mse_loss(adapted_x.std(dim=0), target_feat_std)
                + F.mse_loss(out_c.mean(dim=0), target_out_mean)
                + F.mse_loss(out_c.std(dim=0), target_out_std)
            )
            loss_forget = torch.tensor(0.0, device=self.device)
            if forget_out_mean is not None:
                # Encourage condensed representation distribution to move away from forget mean.
                loss_forget = F.cosine_similarity(
                    out_c.mean(dim=0, keepdim=True),
                    forget_out_mean.unsqueeze(0),
                ).mean()
            loss_reg = (adapter.lora_a.square().mean() + adapter.lora_b.square().mean())
            loss = loss_retain + self.forget_weight * loss_forget + self.reg_weight * loss_reg
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            adapted_x = adapter(base_x).detach().clone()
            adapted_edges = self._build_knn_edges(adapted_x, self.knn_k)
            adapted_targets = teacher(adapted_x, adapted_edges).detach().clone()

        adapted = Data(
            x=adapted_x,
            edge_index=adapted_edges,
            num_nodes=condensed_data.num_nodes,
        )
        if hasattr(condensed_data, 'y') and condensed_data.y is not None:
            adapted.y = condensed_data.y.clone()
        adapted.teacher_logits = adapted_targets
        return adapted, adapter

    def retrain(self, adapted_data, num_classes, num_features):
        """Stage 2 (Retrain): Retrain the full GNN backbone on the adapted condensed graph."""
        adapted_data = adapted_data.to(self.device)
        model = get_model(
            self.args.model, num_features, self.args.hidden_dim, num_classes, self.args
        ).to(self.device)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=self.retrain_lr, weight_decay=self.args.weight_decay
        )

        pos_edges = adapted_data.edge_index
        neg_edges = None
        if self.args.downstream_task == 'link' and pos_edges.size(1) > 0:
            neg_edges = negative_sampling(
                pos_edges,
                num_nodes=adapted_data.num_nodes,
                num_neg_samples=pos_edges.size(1),
            ).to(self.device)

        model.train()
        for _ in range(self.retrain_epochs):
            optimizer.zero_grad(set_to_none=True)
            out = model(adapted_data.x, adapted_data.edge_index)
            if self.args.downstream_task == 'node' and hasattr(adapted_data, 'y') and adapted_data.y is not None:
                if adapted_data.y.ndim == 2:
                    task_loss = F.binary_cross_entropy_with_logits(out, adapted_data.y.float())
                else:
                    task_loss = F.cross_entropy(out, adapted_data.y.long())
                align_loss = F.mse_loss(out, adapted_data.teacher_logits)
                loss = task_loss + 0.5 * align_loss
            else:
                if pos_edges.size(1) > 0 and neg_edges is not None:
                    edges = torch.cat([pos_edges, neg_edges], dim=1)
                    labels = torch.cat([
                        torch.ones(pos_edges.size(1), device=self.device),
                        torch.zeros(neg_edges.size(1), device=self.device),
                    ])
                    scores = (out[edges[0]] * out[edges[1]]).sum(dim=1)
                    task_loss = F.binary_cross_entropy_with_logits(scores, labels)
                else:
                    task_loss = torch.tensor(0.0, device=self.device)
                align_loss = F.mse_loss(out, adapted_data.teacher_logits)
                loss = task_loss + align_loss
            loss.backward()
            optimizer.step()

        model.eval()
        return model

    def unlearn(self, original_model, unlearned_data, num_classes, num_features,
                unlearn_nodes=None, unlearn_edges=None, original_data=None,
                condensed_data=None, stage_callback=None):
        """Run TCGU request-time unlearning (Transfer + Retrain).

        If `condensed_data` is not supplied, pre-condensation is loaded from
        cache (or executed once) BEFORE the request-time timer starts, matching
        Table II and Table V of the paper.
        """
        if original_data is None:
            original_data = unlearned_data
        if condensed_data is None:
            condensed_data = self.precondense(original_model, original_data, use_cache=True)

        start_time = time.time()

        if stage_callback is not None:
            stage_callback('start', 'Transfer')
        adapted_data, _ = self.transfer(
            original_model,
            condensed_data,
            unlearned_data,
            unlearn_nodes=unlearn_nodes,
            unlearn_edges=unlearn_edges,
        )
        if stage_callback is not None:
            stage_callback('end', 'Transfer')

        if stage_callback is not None:
            stage_callback('start', 'Retrain')
        unlearned_model = self.retrain(adapted_data, num_classes, num_features)
        if stage_callback is not None:
            stage_callback('end', 'Retrain')

        unlearn_time = time.time() - start_time
        logger.info(f"TCGU completed in {unlearn_time:.4f}s")
        return unlearned_model, unlearn_time

    @staticmethod
    def count_adjusted_parameters(args, *, num_features, num_classes, trained_model=None):
        """TCGU retrains the full GNN backbone plus the low-rank condensation adapter (Table III)."""
        base = trained_model if trained_model is not None else get_model(
            args.model, num_features, args.hidden_dim, num_classes, args
        )
        actual_module = getattr(args, '_tcgu_actual_module_params', None)
        if actual_module is not None:
            module_params = actual_module
        else:
            n_c = int(getattr(args, 'tcgu_condensed_nodes', 930))
            rank = max(1, min(int(getattr(args, 'tcgu_rank', 32)), n_c, num_features))
            module_params = rank * (n_c + num_features)
        return ParameterBreakdown(
            'TCGU',
            base_params=count_model_parameters(base),
            module_params=module_params,
        )
