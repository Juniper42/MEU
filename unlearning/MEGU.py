import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import k_hop_subgraph, to_scipy_sparse_matrix
from torch_geometric.nn import CorrectAndSmooth
import scipy.sparse as sp
import numpy as np
from logger import get_logger
from utils import ParameterBreakdown, count_model_parameters

logger = get_logger(__name__)


def criterionKD(p, q, T=1.5):
    """KL divergence loss for knowledge distillation."""
    loss_kl = nn.KLDivLoss(reduction="batchmean")
    soft_p = F.log_softmax(p / T, dim=1)
    soft_q = F.softmax(q / T, dim=1).detach()
    return loss_kl(soft_p, soft_q)


def propagate(features, k, adj_norm):
    """Feature propagation over graph for k hops."""
    feature_list = [features]
    for _ in range(k):
        feature_list.append(torch.spmm(adj_norm, feature_list[-1]))
    return feature_list[-1]


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert scipy sparse matrix to torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    return torch.sparse_coo_tensor(indices, torch.from_numpy(sparse_mx.data), torch.Size(sparse_mx.shape)).coalesce()


def normalize_adj(adj, r=0.5):
    """Symmetrically normalize adjacency matrix."""
    adj = adj + sp.eye(adj.shape[0])
    degrees = np.array(adj.sum(1))
    r_inv_sqrt_left = np.power(degrees, r - 1).flatten()
    r_inv_sqrt_left[np.isinf(r_inv_sqrt_left)] = 0.
    r_mat_inv_sqrt_left = sp.diags(r_inv_sqrt_left)
    r_inv_sqrt_right = np.power(degrees, -r).flatten()
    r_inv_sqrt_right[np.isinf(r_inv_sqrt_right)] = 0.
    r_mat_inv_sqrt_right = sp.diags(r_inv_sqrt_right)
    return adj.dot(r_mat_inv_sqrt_left).transpose().dot(r_mat_inv_sqrt_right)


class GATE(nn.Module):
    """Graph Unlearning Operator - linear transformation layer."""
    def __init__(self, dim):
        super().__init__()
        self.lr = nn.Linear(dim, dim)
    def forward(self, x):
        return self.lr(x.clone())


class MEGUModelWrapper(nn.Module):
    """Wrapper for MEGU evaluation pipeline."""
    def __init__(self, original_model, operator, correct_and_smooth_fn, preds, train_mask, edge_index_unlearn):
        super().__init__()
        self.original_model = original_model
        self.operator = operator
        self.correct_and_smooth_fn = correct_and_smooth_fn
        self.preds = preds
        self.train_mask = train_mask
        self.edge_index_unlearn = edge_index_unlearn
    def forward(self, x, edge_index):
        self.original_model.eval()
        with torch.no_grad():
            out = self.original_model(x, edge_index)
            y_soft = F.softmax(out, dim=-1)
            return self.correct_and_smooth_fn(y_soft, self.preds, self.train_mask, edge_index)
    def to(self, device):
        self.original_model = self.original_model.to(device)
        self.operator = self.operator.to(device)
        self.preds = self.preds.to(device)
        self.train_mask = self.train_mask.to(device)
        self.edge_index_unlearn = self.edge_index_unlearn.to(device)
        return self


class MEGU:
    """
    MEGU: Joint optimization of predictive and unlearning modules.
    - Predictive Module: Frozen model + linear operator
    - Unlearning Module: HIN selection + topology propagation
    - Mutual Evolution: Joint optimization
    """

    def __init__(self, args, device):
        self.args = args
        self.device = device
        self.unlearn_lr = args.megu_unlearn_lr
        self.kappa = args.megu_kappa
        self.alpha1 = args.megu_alpha1
        self.alpha2 = args.megu_alpha2
        self.num_epochs = args.megu_epochs
        self.num_correction_layers = args.megu_num_correction_layers
        self.num_smoothing_layers = args.megu_num_smoothing_layers
        self.num_layers = args.megu_num_layers
        self.T = args.megu_kd_temperature

    def reverse_features(self, features, unlearn_nodes):
        """Create inverse features for unlearning nodes."""
        reverse_features = features.clone()
        for idx in unlearn_nodes:
            reverse_features[idx] = 1 - reverse_features[idx]
        return reverse_features

    def select_high_influence_nodes(self, features, adj, unlearn_nodes, num_nodes):
        """Select nodes highly influenced by unlearning via feature propagation."""
        unlearn_nodes_t = torch.as_tensor(unlearn_nodes, dtype=torch.long, device=features.device)
        temp_features = features.clone()
        pfeatures = propagate(temp_features, self.num_layers, adj)
        reverse_feature = self.reverse_features(temp_features, unlearn_nodes_t)
        re_pfeatures = propagate(reverse_feature, self.num_layers, adj)

        cos = nn.CosineSimilarity()
        sim = cos(pfeatures, re_pfeatures)

        alpha, gamma, max_val = 0.1, 0.1, 0.
        while True:
            influence_nodes = torch.nonzero(sim <= alpha, as_tuple=False).flatten().cpu()
            if influence_nodes.numel() > 0:
                temp_max = torch.max(sim[influence_nodes.to(sim.device)])
            else:
                alpha += gamma
                continue
            if temp_max.item() == max_val:
                break
            max_val = temp_max.item()
            alpha += gamma

        neighborkhop, _, _, _ = k_hop_subgraph(
            unlearn_nodes_t, self.num_layers, self._edge_index, num_nodes=num_nodes)
        neighborkhop_cpu = neighborkhop.cpu().numpy()
        unlearn_nodes_cpu = unlearn_nodes_t.cpu().numpy()
        influence_nodes_cpu = influence_nodes.numpy()

        neighbor_nodes = [
            int(idx) for idx in influence_nodes_cpu
            if int(idx) in neighborkhop_cpu and int(idx) not in unlearn_nodes_cpu
        ]

        mask = torch.zeros(num_nodes, dtype=torch.bool, device=features.device)
        if neighbor_nodes:
            mask[torch.tensor(neighbor_nodes, dtype=torch.long, device=features.device)] = True
        return mask

    def correct_and_smooth(self, y_soft, preds, train_mask, edge_index):
        """Apply CorrectAndSmooth for topology-aware propagation."""
        y_soft = self._cs.correct(y_soft, preds[train_mask], train_mask, edge_index)
        return self._cs.smooth(y_soft, preds[train_mask], train_mask, edge_index)

    def unlearn(self, original_model, data, num_classes, num_features,
                unlearn_nodes=None, unlearn_edges=None):
        start_time = time.time()

        data = data.to(self.device)
        x, edge_index, y = data.x, data.edge_index, data.y
        train_mask = data.train_mask
        train_indices = torch.where(train_mask)[0].cpu().numpy()
        self._edge_index = data.edge_index

        edge_index_np = data.edge_index.cpu().numpy()
        unique_indices = np.where(edge_index_np[0] < edge_index_np[1])[0]
        unique_edge_index = edge_index_np[:, unique_indices]
        num_edges_total = edge_index_np.shape[1]

        unlearn_task = self.args.unlearning_task
        unlearn_ratio = float(self.args.unlearning_ratio)

        if unlearn_task == 'node':
            target_size = max(1, int(len(train_indices) * unlearn_ratio))
            target_size = min(target_size, len(train_indices))
            unique_nodes = np.random.choice(len(train_indices), target_size, replace=False)
            real_unlearn_nodes = train_indices[unique_nodes]
            self.temp_node = torch.as_tensor(real_unlearn_nodes, dtype=torch.long, device=self.device)
            delete_mask = (
                np.isin(unique_edge_index[0], real_unlearn_nodes)
                | np.isin(unique_edge_index[1], real_unlearn_nodes)
            )
            remain_indices = unique_indices[~delete_mask]
        else:
            remove_indices = np.random.choice(
                unique_indices, max(1, int(unique_indices.shape[0] * unlearn_ratio)), replace=False)
            remain_indices = np.setdiff1d(unique_indices, remove_indices)

        if unlearn_task == 'edge' and remain_indices.size > 0:
            unique_encode = unique_edge_index[0] * num_edges_total * 2 + unique_edge_index[1]
            unique_encode_not = edge_index_np[1] * num_edges_total * 2 + edge_index_np[0]
            sort_indices = np.argsort(unique_encode_not)
            pos = np.searchsorted(unique_encode_not, unique_encode, sorter=sort_indices)
            valid = unique_encode_not[sort_indices[pos]] == unique_encode
            remain_indices_not = unique_indices[sort_indices[pos[valid]]]
            remain_indices = np.union1d(remain_indices, remain_indices_not)

        edge_index_unlearn = torch.from_numpy(edge_index_np[:, remain_indices]).long().to(self.device)

        adj = sparse_mx_to_torch_sparse_tensor(
            normalize_adj(to_scipy_sparse_matrix(edge_index.cpu()))).to(self.device)
        self.neighbor_nodes_mask = self.select_high_influence_nodes(
            x, adj, self.temp_node, data.num_nodes).to(self.device)

        operator = GATE(num_classes).to(self.device)
        optimizer = torch.optim.SGD(
            [{'params': original_model.parameters()}, {'params': operator.parameters()}],
            lr=self.unlearn_lr)

        self._cs = CorrectAndSmooth(
            num_correction_layers=self.num_correction_layers, correction_alpha=self.alpha1,
            num_smoothing_layers=self.num_smoothing_layers, smoothing_alpha=self.alpha2,
            autoscale=False, scale=1.)

        original_model.eval()
        with torch.no_grad():
            preds_logits = original_model(x, edge_index)
            preds = torch.argmax(preds_logits, dim=1).type_as(y)

        for epoch in range(self.num_epochs):
            original_model.train()
            operator.train()
            optimizer.zero_grad()

            out_ori = original_model(x, edge_index_unlearn)
            out = operator(out_ori)

            temp_idx = self.temp_node.long()
            loss_u = (criterionKD(out_ori[temp_idx], out[temp_idx], self.T) -
                      F.cross_entropy(out[temp_idx], preds[temp_idx]))

            neighbor_nodes = torch.where(self.neighbor_nodes_mask)[0]
            loss_r = (criterionKD(out[neighbor_nodes], out_ori[neighbor_nodes], self.T) +
                      F.cross_entropy(out_ori[neighbor_nodes], preds[neighbor_nodes]))

            loss = self.kappa * loss_u + loss_r
            loss.backward()
            optimizer.step()

        original_model.eval()
        with torch.no_grad():
            test_out = original_model(x, edge_index_unlearn)

        y_soft = self.correct_and_smooth(F.softmax(test_out, dim=-1), preds, train_mask, edge_index_unlearn)

        unlearn_time = time.time() - start_time
        logger.info(f"MEGU completed in {unlearn_time:.4f}s")

        final_model = MEGUModelWrapper(original_model, operator, self.correct_and_smooth,
                                       preds, train_mask, edge_index_unlearn)
        return final_model, unlearn_time

    @staticmethod
    def count_adjusted_parameters(args, *, num_features, num_classes, trained_model=None):
        """MEGU jointly optimizes the base model and a `GATE(num_classes)` operator."""
        from train import get_model as _get_model
        base = trained_model if trained_model is not None else _get_model(
            args.model, num_features, args.hidden_dim, num_classes, args
        )
        module_params = num_classes * num_classes + num_classes
        return ParameterBreakdown(
            'MEGU',
            base_params=count_model_parameters(base),
            module_params=module_params,
        )