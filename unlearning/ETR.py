import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import k_hop_subgraph, negative_sampling
from torch_geometric.data import Data
from logger import get_logger
from train import get_model
from utils import ParameterBreakdown, count_model_parameters

logger = get_logger(__name__)


def _filter_edge_index(edge_index, node_indices, reindex=True):
    """Filter edges to only include those with both endpoints in node_indices."""
    assert np.all(np.diff(node_indices) >= 0)
    edge_index = edge_index.cpu() if isinstance(edge_index, torch.Tensor) else edge_index
    node_index = np.isin(edge_index, node_indices)
    col_index = np.nonzero(np.logical_and(node_index[0], node_index[1]))[0]
    edge_index = edge_index[:, col_index]
    return np.searchsorted(node_indices, edge_index) if reindex else edge_index


def _get_dataset_train(data):
    """Construct training subgraph from data."""
    train_indices = np.nonzero(data.train_mask.cpu().numpy())[0]
    edge_index = _filter_edge_index(data.edge_index, train_indices, reindex=False)
    if edge_index.shape[1] == 0:
        edge_index = torch.tensor([[1, 2], [2, 1]])
    dataset_train = Data(x=data.x, edge_index=edge_index, y=data.y,
                       train_mask=data.train_mask, test_mask=data.test_mask)
    dataset_train.train_indices = train_indices
    dataset_train.num_nodes = data.num_nodes
    return dataset_train


def _get_influence_nodes(unlearn_nodes, edge_index, hops=2, unlearn_task='node'):
    """Find nodes influenced by unlearning within k hops."""
    influenced_nodes = np.asarray(unlearn_nodes).astype(np.int64)
    edge_index_np = edge_index.cpu().numpy() if isinstance(edge_index, torch.Tensor) else np.asarray(edge_index)
    for _ in range(hops):
        mask = np.isin(edge_index_np[0], influenced_nodes)
        neighbor_nodes = edge_index_np[1, mask]
        influenced_nodes = np.unique(np.append(influenced_nodes, neighbor_nodes))
    return np.setdiff1d(influenced_nodes, unlearn_nodes) if unlearn_task == 'node' else influenced_nodes


def _get_subgraph(node_id, data, hops=2):
    """Extract k-hop subgraph around specified nodes."""
    node_id = np.asarray(node_id).astype(np.int64)
    node_id = node_id[np.isin(node_id, data.edge_index.cpu().numpy())]
    subset, edge_index, mapping, edge_mask = k_hop_subgraph(
        torch.tensor(node_id, dtype=torch.long), hops, data.edge_index, relabel_nodes=True)
    subgraph = Data(x=data.x[subset] if data.x is not None else None,
                   edge_index=edge_index, y=data.y[subset] if data.y is not None else None)
    subgraph.batch_size = len(node_id)
    subgraph.mapping = mapping
    subgraph.num_nodes = subset.shape[0]
    return subgraph


def _update_edge_index_unlearn(edge_index, delete_nodes, delete_edge_index=None, unlearn_task='node'):
    """Remove edges connected to deleted nodes."""
    edge_index = np.asarray(edge_index)
    unique_indices = np.where(edge_index[0] < edge_index[1])[0]
    unique_indices_not = np.where(edge_index[0] > edge_index[1])[0]
    if unlearn_task == 'edge':
        remain_indices = np.setdiff1d(unique_indices, delete_edge_index)
    else:
        unique_edge_index = edge_index[:, unique_indices]
        delete_edge_indices = np.logical_or(
            np.isin(unique_edge_index[0], delete_nodes), np.isin(unique_edge_index[1], delete_nodes))
        remain_indices = np.where(np.logical_not(delete_edge_indices))[0]
    remain_encode = edge_index[0, remain_indices] * edge_index.shape[1] * 2 + edge_index[1, remain_indices]
    unique_encode_not = edge_index[1, unique_indices_not] * edge_index.shape[1] * 2 + edge_index[0, unique_indices_not]
    sort_indices = np.argsort(unique_encode_not)
    remain_indices_not = unique_indices_not[sort_indices[np.searchsorted(unique_encode_not, remain_encode, sorter=sort_indices)]]
    return torch.from_numpy(edge_index[:, np.union1d(remain_indices, remain_indices_not)])


class ETR:
    """
    ETR (Erase then Rectify): Two-phase parameter editing.
    Erase: Scale parameters based on Fisher importance.
    Rectify: One-step gradient descent on remaining data.
    """
    
    def __init__(self, args, device):
        self.args = args
        self.device = device
        self.erase_ratio = float(args.etr_erase_ratio)
        self.lam = float(args.etr_lambda)
        etr_hops = getattr(args, 'etr_hops', None)
        self.hops = int(etr_hops) if etr_hops is not None else int(args.num_layers)
        self.label_smoothing = float(args.etr_label_smoothing)

    def zerolike_params_dict(self, model):
        return dict([(k, torch.zeros_like(p, device=p.device)) for k, p in model.named_parameters()])

    def modify_weight_ef(self, model, param_imp_all, param_imp_before, k):
        with torch.no_grad():
            for (_, p), (_, aimp), (_, bimp) in zip(model.named_parameters(), param_imp_all.items(), param_imp_before.items()):
                b = torch.min(torch.nan_to_num(aimp / bimp, nan=1.0, posinf=1.0), torch.ones_like(bimp))
                q = torch.quantile(b, k)
                safe_q = torch.where(q > 0, q, torch.ones_like(q))
                locations = b <= q
                p[locations] = p[locations].mul(b[locations] / safe_q)

    def modify_weight(self, model, param_imp_all, param_imp_unlearn, param_imp_influence, k):
        with torch.no_grad():
            for (_, p), (_, oimp), (_, uimp), (_, nimp) in zip(
                model.named_parameters(), param_imp_all.items(), param_imp_unlearn.items(), param_imp_influence.items()):
                b1 = torch.min(torch.nan_to_num(oimp / uimp, nan=1.0, posinf=1.0), torch.ones_like(oimp))
                b2 = torch.min(torch.nan_to_num(oimp.pow(2) / (uimp * nimp), nan=1.0, posinf=1.0), torch.ones_like(oimp))
                q1, q2 = torch.quantile(b1, k), torch.quantile(b2, k)
                loc1, loc2 = b1 <= q1, b2 <= q2
                loc2[loc1] = False
                p[loc1] = p[loc1].mul(b1[loc1] / torch.where(q1 > 0, q1, torch.ones_like(q1)))
                p[loc2] = p[loc2].mul(b2[loc2] / torch.where(q2 > 0, q2, torch.ones_like(q2)))

    def modify_weight2(self, model, grad_all, grad_f, grad_k, grad_u, l, u_num, i_num, num):
        with torch.no_grad():
            m = num - u_num
            for (_, p), (_, ap), (_, fp), (_, kp), (_, up) in zip(
                model.named_parameters(), grad_all.items(), grad_f.items(), grad_k.items(), grad_u.items()):
                p.sub_(l * (ap * num / m - fp * u_num / m - kp * i_num / m + up * i_num / m))

    def modify_weight2_ef(self, model, grad_all, grad_k, grad_u, l, i_num, num):
        with torch.no_grad():
            for (_, p), (_, ap), (_, kp), (_, up) in zip(
                model.named_parameters(), grad_all.items(), grad_k.items(), grad_u.items()):
                p.sub_(l * (ap - kp * i_num / num + up * i_num / num))

    def _compute_loss(self, output, data, criterion, batch=False, batch_size=None, mapping=None):
        if self.args.downstream_task == 'link':
            pos_edges = data.edge_index.to(self.device)
            if pos_edges.size(1) == 0:
                return output.sum() * 0.0
            neg_edges = negative_sampling(
                pos_edges, num_nodes=data.num_nodes, num_neg_samples=pos_edges.size(1)
            ).to(self.device)
            edges = torch.cat([pos_edges, neg_edges], dim=1)
            labels = torch.cat([
                torch.ones(pos_edges.size(1), device=self.device),
                torch.zeros(neg_edges.size(1), device=self.device),
            ])
            scores = (output[edges[0]] * output[edges[1]]).sum(dim=1)
            return F.binary_cross_entropy_with_logits(scores, labels)

        y = data.y.to(self.device)
        if batch:
            bs = batch_size if batch_size is not None else data.batch_size
            tgt = mapping[:bs].to(self.device) if mapping is not None else torch.arange(bs, device=self.device)
            logits = output[tgt]
            targets = y[tgt]
        else:
            mask = data.train_mask.to(self.device)
            logits = output[mask]
            targets = y[mask]

        if targets.ndim == 2:
            return F.binary_cross_entropy_with_logits(logits, targets.float())
        return criterion(logits, targets.long())

    def get_grad_and_info(self, model, data, optimizer, criterion, batch=False, batch_size=None, mapping=None):
        model.train()
        param_grad = self.zerolike_params_dict(model)
        param_imp = self.zerolike_params_dict(model)
        optimizer.zero_grad()
        x = data.x.to(self.device) if isinstance(data.x, torch.Tensor) else data.x
        output = model(x, data.edge_index.to(self.device))
        loss = self._compute_loss(
            output, data, criterion, batch=batch, batch_size=batch_size, mapping=mapping
        )
        loss.backward()
        for (_, p), (_, imp), (_, imp2) in zip(model.named_parameters(), param_grad.items(), param_imp.items()):
            if p.grad is not None:
                imp.data += p.grad.data.clone()
                imp2.data += p.grad.data.clone().pow(2)
        return param_grad, param_imp

    def unlearn(self, original_model, original_data, num_classes, num_features,
                unlearn_nodes=None, unlearn_edges=None, unlearned_data=None,
                stage_callback=None):
        device = self.device
        original_model = original_model.to(device)
        original_data = original_data.to(device)
        unlearn_task = self.args.unlearning_task

        if unlearn_task == 'node':
            if unlearn_nodes is None:
                raise ValueError("ETR node unlearning requires 'unlearn_nodes'.")
            unlearn_nodes_np = unlearn_nodes.detach().cpu().numpy().astype(np.int64)
        else:
            if unlearn_edges is None:
                raise ValueError("ETR edge unlearning requires 'unlearn_edges'.")
            unlearn_nodes_np = np.unique(unlearn_edges.detach().cpu().numpy().astype(np.int64))

        dataset_train = _get_dataset_train(original_data)
        get_hops = self.hops if unlearn_task == 'node' else 1
        influenced_nodes = _get_influence_nodes(
            unlearn_nodes_np, dataset_train.edge_index, hops=get_hops, unlearn_task=unlearn_task
        )

        if unlearned_data is not None:
            unlearned_edge_index = _filter_edge_index(
                unlearned_data.edge_index, dataset_train.train_indices, reindex=False
            )
            if unlearned_edge_index.shape[1] == 0:
                unlearned_edge_index = torch.tensor([[1, 2], [2, 1]])
        else:
            unlearned_edge_index = _update_edge_index_unlearn(
                dataset_train.edge_index.cpu().numpy(), unlearn_nodes_np, unlearn_task=unlearn_task
            )

        dataset_train_unlearned = Data(
            x=original_data.x,
            edge_index=unlearned_edge_index,
            y=getattr(original_data, 'y', None),
            train_mask=original_data.train_mask.clone(),
            test_mask=original_data.test_mask.clone(),
            num_nodes=original_data.num_nodes,
        )
        if unlearn_task == 'node':
            dataset_train_unlearned.train_mask[unlearn_nodes_np] = False

        unlearn_subgraph = _get_subgraph(unlearn_nodes_np, dataset_train, hops=self.hops)
        influenced_subgraph = _get_subgraph(influenced_nodes, dataset_train, hops=self.hops)
        influenced_subgraph_unlearned = _get_subgraph(influenced_nodes, dataset_train_unlearned, hops=self.hops)

        for ds in [
            unlearn_subgraph,
            influenced_subgraph,
            influenced_subgraph_unlearned,
            dataset_train,
            dataset_train_unlearned,
            original_data,
        ]:
            ds.to(device)

        model_unlearn = get_model(
            self.args.model, num_features, self.args.hidden_dim, num_classes, self.args
        ).to(device)
        model_unlearn.load_state_dict(original_model.state_dict())
        initial_params = [p.detach().clone() for p in model_unlearn.parameters()]

        optimizer_u = torch.optim.Adam(
            model_unlearn.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay
        )
        criterion = nn.CrossEntropyLoss(label_smoothing=self.label_smoothing).to(device)

        # Sec. 5.4 (Table V): include Fisher estimation on G in request time and Load.
        start = time.time()

        if stage_callback is not None:
            stage_callback('start', 'Fisher on G')
        grad_ori_all, param_imp_all = self.get_grad_and_info(
            model_unlearn, dataset_train, optimizer_u, criterion
        )
        if stage_callback is not None:
            stage_callback('end', 'Fisher on G')

        if stage_callback is not None:
            stage_callback('start', 'Erase')
        if unlearn_task == 'node':
            grad_ori_f, param_imp_unlearn = self.get_grad_and_info(
                model_unlearn, unlearn_subgraph, optimizer_u, criterion, batch=True,
                batch_size=unlearn_subgraph.batch_size, mapping=unlearn_subgraph.mapping
            )
        else:
            grad_ori_f = param_imp_unlearn = None

        grad_ori_k, param_imp_influence = self.get_grad_and_info(
            model_unlearn, influenced_subgraph, optimizer_u, criterion, batch=True,
            batch_size=influenced_subgraph.batch_size, mapping=influenced_subgraph.mapping
        )

        if unlearn_task == 'node':
            self.modify_weight(
                model_unlearn, param_imp_all, param_imp_unlearn, param_imp_influence, self.erase_ratio
            )
        else:
            self.modify_weight_ef(
                model_unlearn, param_imp_all, param_imp_influence, self.erase_ratio
            )
        if stage_callback is not None:
            stage_callback('end', 'Erase')

        if stage_callback is not None:
            stage_callback('start', 'Rectify')
        grad_u, _ = self.get_grad_and_info(
            model_unlearn, influenced_subgraph_unlearned, optimizer_u, criterion, batch=True,
            batch_size=influenced_subgraph_unlearned.batch_size,
            mapping=influenced_subgraph_unlearned.mapping,
        )

        if unlearn_task == 'node':
            self.modify_weight2(
                model_unlearn, grad_ori_all, grad_ori_f, grad_ori_k, grad_u, self.lam,
                u_num=len(unlearn_nodes_np), i_num=len(influenced_nodes),
                num=int(dataset_train.train_mask.sum().item()),
            )
        else:
            self.modify_weight2_ef(
                model_unlearn, grad_ori_all, grad_ori_k, grad_u, self.lam,
                i_num=len(influenced_nodes), num=int(dataset_train.train_mask.sum().item()),
            )
        if stage_callback is not None:
            stage_callback('end', 'Rectify')

        end = time.time()

        with torch.no_grad():
            modified_count = sum(
                int((p.detach() != p0).sum().item())
                for p, p0 in zip(model_unlearn.parameters(), initial_params)
            )
        self.args._etr_actual_adjusted_params = modified_count

        for var in [
            grad_ori_all, grad_ori_k, grad_u, grad_ori_f,
            param_imp_all, param_imp_influence, param_imp_unlearn, initial_params,
        ]:
            if var is not None:
                del var
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        unlearn_time = end - start
        logger.info(
            f"ETR completed in {unlearn_time:.4f}s "
            f"(task={unlearn_task}, |Df|={len(unlearn_nodes_np)}, |Dk|={len(influenced_nodes)}, "
            f"adjusted_params={modified_count:,})"
        )
        return model_unlearn, unlearn_time

    @staticmethod
    def count_adjusted_parameters(args, *, num_features, num_classes, trained_model=None):
        """Return the number of parameters edited by ETR (Table III)."""
        actual = getattr(args, '_etr_actual_adjusted_params', None)
        if actual is not None:
            return ParameterBreakdown('ETR', base_params=actual)
        base = trained_model if trained_model is not None else get_model(
            args.model, num_features, args.hidden_dim, num_classes, args
        )
        return ParameterBreakdown('ETR', base_params=count_model_parameters(base))
