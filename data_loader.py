import torch
import torch.nn.functional as F
import numpy as np
from torch_geometric.datasets import (
    Planetoid,
    Coauthor,
    Reddit,
    Reddit2,
    CitationFull,
    Yelp,
    WordNet18RR,
)
from torch_geometric.transforms import NormalizeFeatures
from torch_geometric.utils import to_undirected, add_self_loops, subgraph, negative_sampling as pyg_negative_sampling
from torch_geometric.data import Data
import os
import pickle
import hashlib
from logger import get_logger

logger = get_logger(__name__)


def extract_subgraph(data, ratio=0.1, preserve_distribution=True, seed=42):
    """
    Extract a representative subgraph maintaining structural properties.
    Uses degree-stratified sampling for distribution preservation.
    """
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    
    num_nodes_target = max(1, int(data.num_nodes * ratio))
    
    if data.num_nodes <= num_nodes_target:
        logger.info(f"Graph has {data.num_nodes} nodes, returning original (target: {num_nodes_target})")
        return data
    
    original_density = data.edge_index.size(1) / (data.num_nodes * (data.num_nodes - 1) / 2)
    logger.info(f"Extracting subgraph: {num_nodes_target} nodes from {data.num_nodes} (density={original_density:.6f})...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    edge_index = data.edge_index.to(device)
    num_edges = edge_index.size(1)
    
    if preserve_distribution:
        degrees = torch.zeros(data.num_nodes, dtype=torch.long, device=device)
        degrees.scatter_add_(0, edge_index[0], torch.ones(num_edges, dtype=torch.long, device=device))
        degrees.scatter_add_(0, edge_index[1], torch.ones(num_edges, dtype=torch.long, device=device))
        
        degree_percentiles = torch.quantile(degrees.float(), torch.tensor([0.2, 0.4, 0.6, 0.8], device=device))
        
        layers = []
        for i in range(5):
            if i == 0:
                mask = degrees <= degree_percentiles[0]
            elif i == 4:
                mask = degrees > degree_percentiles[3]
            else:
                mask = (degrees > degree_percentiles[i-1]) & (degrees <= degree_percentiles[i])
            
            layer_nodes = torch.where(mask)[0]
            if len(layer_nodes) > 0:
                layers.append(layer_nodes)
        
        sampled_nodes = []
        for layer in layers:
            if len(layer) == 0:
                continue
            
            layer_ratio = len(layer) / data.num_nodes
            layer_target = max(1, int(num_nodes_target * layer_ratio))
            
            if len(layer) <= layer_target:
                sampled_nodes.extend(layer.tolist())
            else:
                perm = torch.randperm(len(layer), device=device)
                sampled_layer = layer[perm[:layer_target]]
                sampled_nodes.extend(sampled_layer.tolist())
        
        if len(sampled_nodes) < num_nodes_target:
            remaining = num_nodes_target - len(sampled_nodes)
            sampled_set = set(sampled_nodes)
            unsampled = [i for i in range(data.num_nodes) if i not in sampled_set]
            
            if len(unsampled) >= remaining:
                additional = rng.choice(unsampled, remaining, replace=False)
                sampled_nodes.extend(additional.tolist())
        
        elif len(sampled_nodes) > num_nodes_target:
            sampled_nodes = rng.choice(sampled_nodes, num_nodes_target, replace=False).tolist()
        
        sampled_nodes = torch.tensor(sampled_nodes, dtype=torch.long)
    else:
        sampled_nodes = torch.randperm(data.num_nodes, device=device)[:num_nodes_target].cpu()
    
    sampled_nodes = torch.sort(sampled_nodes)[0]
    
    subgraph_result = subgraph(
        sampled_nodes, data.edge_index, relabel_nodes=True, return_edge_mask=True
    )
    
    if len(subgraph_result) == 3:
        edge_index, second_value, third_value = subgraph_result
        if hasattr(data, 'edge_attr') and data.edge_attr is not None:
            extracted_edge_attr = second_value
            edge_mask = third_value
        else:
            extracted_edge_attr = None
            edge_mask = second_value
    elif len(subgraph_result) == 4:
        subset, edge_index, mapping, edge_mask = subgraph_result
        extracted_edge_attr = None
    elif len(subgraph_result) == 2:
        edge_index, edge_mask = subgraph_result
        extracted_edge_attr = None
    else:
        edge_index = subgraph_result[0] if len(subgraph_result) > 0 else data.edge_index
        edge_mask = subgraph_result[-1] if len(subgraph_result) > 1 else torch.ones(data.edge_index.size(1), dtype=torch.bool)
        extracted_edge_attr = None
    
    subgraph_data = Data()
    
    if hasattr(data, 'x') and data.x is not None:
        subgraph_data.x = data.x[sampled_nodes]
    else:
        subgraph_data.x = torch.eye(len(sampled_nodes))
    
    if hasattr(data, 'y') and data.y is not None:
        subgraph_data.y = data.y[sampled_nodes]
    
    subgraph_data.edge_index = edge_index
    
    if extracted_edge_attr is not None:
        subgraph_data.edge_attr = extracted_edge_attr
    elif hasattr(data, 'edge_attr') and data.edge_attr is not None:
        subgraph_data.edge_attr = data.edge_attr[edge_mask]
    
    for key in data.keys():
        if key not in ['x', 'y', 'edge_index', 'edge_attr'] and hasattr(data, key):
            attr = getattr(data, key)
            if attr is not None and hasattr(attr, 'size') and len(attr.size()) > 0:
                if attr.size(0) == data.num_nodes:
                    setattr(subgraph_data, key, attr[sampled_nodes])
                elif attr.size(0) == data.edge_index.size(1):
                    setattr(subgraph_data, key, attr[edge_mask])
                else:
                    setattr(subgraph_data, key, attr)
    
    original_density = data.edge_index.size(1) / (data.num_nodes * (data.num_nodes - 1) / 2)
    subgraph_density = edge_index.size(1) / (len(sampled_nodes) * (len(sampled_nodes) - 1) / 2)
    density_ratio = subgraph_density / original_density
    
    logger.info(f"Extracted subgraph: {len(sampled_nodes)} nodes, {edge_index.size(1)} edges")
    logger.info(f"Density ratio: {density_ratio:.2f}x {'(good)' if 0.8 <= density_ratio <= 1.2 else '(significant deviation)'}")
    
    return subgraph_data


DATASET_LOADERS = {
    'Cora': lambda root, name, transform: Planetoid(root=root, name=name, transform=transform),
    'CiteSeer': lambda root, name, transform: Planetoid(root=root, name=name, transform=transform),
    'PubMed': lambda root, name, transform: Planetoid(root=root, name=name, transform=transform),
    'CS': lambda root, name, transform: Coauthor(root=root, name=name, transform=transform),
    'Physics': lambda root, name, transform: Coauthor(root=root, name=name, transform=transform),
}


def load_dataset(dataset_name, data_dir='data', seed=42, subgraph_ratio=1.0):
    """Load graph dataset with automatic preprocessing.

    By default (`subgraph_ratio=1.0`), loads the full graph matching Table II
    of the paper (DBLP, Physics, WordNet18RR, Yelp, Reddit). Set
    `subgraph_ratio < 1.0` only for lightweight debugging on smaller GPUs.
    """
    os.makedirs(data_dir, exist_ok=True)

    if dataset_name in ['Cora', 'CiteSeer', 'PubMed']:
        dataset = Planetoid(
            root=os.path.join(data_dir, dataset_name),
            name=dataset_name,
            transform=NormalizeFeatures()
        )
    elif dataset_name == 'CS':
        dataset = Coauthor(
            root=os.path.join(data_dir, 'CS'),
            name='CS',
            transform=NormalizeFeatures()
        )
    elif dataset_name == 'Physics':
        dataset = Coauthor(
            root=os.path.join(data_dir, 'Physics'),
            name='Physics',
            transform=NormalizeFeatures()
        )
    elif dataset_name == 'Reddit':
        dataset = Reddit(
            root=os.path.join(data_dir, 'Reddit'),
            transform=NormalizeFeatures()
        )
    elif dataset_name == 'Reddit2':
        dataset = Reddit2(
            root=os.path.join(data_dir, 'Reddit2'),
            transform=NormalizeFeatures()
        )
    elif dataset_name == 'WordNet18RR':
        dataset = WordNet18RR(
            root=os.path.join(data_dir, 'WordNet18RR')
        )
    elif dataset_name == 'DBLP':
        dataset = CitationFull(
            root=os.path.join(data_dir, 'DBLP'),
            transform=NormalizeFeatures(),
            name="DBLP"
        )
    elif dataset_name == 'Yelp':
        dataset = Yelp(
            root=os.path.join(data_dir, 'Yelp'),
            transform=NormalizeFeatures()
        )
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    data = dataset[0]

    # WordNet18RR is a knowledge graph without raw node features; synthesize
    # deterministic normalized node features so all GNN backbones can run on it.
    if not hasattr(data, 'x') or data.x is None:
        feat_dim = 128
        generator = torch.Generator().manual_seed(seed)
        raw_features = torch.randn((data.num_nodes, feat_dim), generator=generator)
        data.x = F.normalize(raw_features, p=2, dim=1)
        logger.info(
            f"{dataset_name} has no raw node features; generated deterministic "
            f"normalized features of shape {tuple(data.x.shape)}"
        )

    if subgraph_ratio is not None and 0.0 < subgraph_ratio < 1.0:
        data = extract_subgraph(
            data,
            ratio=subgraph_ratio,
            preserve_distribution=True,
            seed=seed,
        )
        logger.info(f"Subgraph extracted (ratio={subgraph_ratio}), nodes: {data.num_nodes}")

    data.edge_index = to_undirected(data.edge_index)
    data.edge_index, _ = add_self_loops(data.edge_index, num_nodes=data.num_nodes)

    if hasattr(data, 'x') and data.x is not None:
        num_features = data.x.size(1)
    else:
        num_features = dataset.num_features

    try:
        num_classes = int(dataset.num_classes)
    except Exception:
        num_classes = 0
    if num_classes <= 0:
        if hasattr(data, 'y') and data.y is not None:
            if data.y.ndim == 2:
                num_classes = int(data.y.size(1))
            else:
                num_classes = int(data.y.max().item()) + 1
        else:
            num_classes = 1

    return data, num_classes, num_features


def create_train_val_test_split(data, args, test_size=0.2, val_size=0.0, seed=42, use_cache=True):
    """Create stratified train/val/test split with caching."""
    cache_key = f"split_{args.dataset}_{data.num_nodes}_{test_size}_{val_size}_{seed}"
    cache_hash = hashlib.md5(cache_key.encode()).hexdigest()
    cache_file = f".cache/split_{cache_hash}.pkl"
    
    os.makedirs('.cache', exist_ok=True)
    
    if use_cache and os.path.exists(cache_file):
        with open(cache_file, 'rb') as f:
            masks = pickle.load(f)
        data.train_mask = masks['train_mask']
        data.val_mask = masks['val_mask']
        data.test_mask = masks['test_mask']
        logger.info("Loaded split from cache")
        return data
    
    torch.manual_seed(seed)
    
    num_nodes = data.num_nodes
    indices = torch.randperm(num_nodes)
    
    test_nodes = int(test_size * num_nodes)
    val_nodes = int(val_size * num_nodes) if val_size > 0 else 0
    train_nodes = num_nodes - test_nodes - val_nodes
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    train_mask = torch.zeros(num_nodes, dtype=torch.bool, device=device)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool, device=device)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool, device=device)
    
    train_mask[indices[:train_nodes]] = True
    test_mask[indices[train_nodes:train_nodes + test_nodes]] = True
    
    if val_size > 0:
        val_mask[indices[train_nodes + test_nodes:]] = True
    else:
        val_mask = test_mask.clone()
    
    data.train_mask = train_mask.cpu()
    data.val_mask = val_mask.cpu()
    data.test_mask = test_mask.cpu()
    
    if use_cache:
        masks = {
            'train_mask': data.train_mask,
            'val_mask': data.val_mask,
            'test_mask': data.test_mask
        }
        with open(cache_file, 'wb') as f:
            pickle.dump(masks, f)
        logger.info(f"Split cached to {cache_file}")
    
    return data


def create_unlearning_data(data, unlearning_type='node', unlearning_ratio=0.05, seed=42):
    """Create data for unlearning by removing nodes or edges."""
    torch.manual_seed(seed)
    
    if unlearning_type == 'node':
        return create_node_unlearning_data(data, unlearning_ratio)
    elif unlearning_type == 'edge':
        return create_edge_unlearning_data(data, unlearning_ratio)
    else:
        raise ValueError(f"Unsupported unlearning type: {unlearning_type}")


def create_node_unlearning_data(data, unlearning_ratio):
    """Remove nodes and associated edges for node unlearning."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    num_nodes = data.num_nodes
    num_unlearn = int(num_nodes * unlearning_ratio)
    
    unlearn_nodes = torch.randperm(num_nodes, device=device)[:num_unlearn]
    
    all_nodes = torch.arange(num_nodes, device=device)
    remaining_mask = torch.ones(num_nodes, dtype=torch.bool, device=device)
    remaining_mask[unlearn_nodes] = False
    remaining_nodes = all_nodes[remaining_mask]
    
    unlearned_data = data.clone()
    
    edge_index_cuda = data.edge_index.to(device)
    unlearn_nodes_cuda = unlearn_nodes.to(device)
    
    src_mask = (edge_index_cuda[0].unsqueeze(1) == unlearn_nodes_cuda.unsqueeze(0)).any(dim=1)
    dst_mask = (edge_index_cuda[1].unsqueeze(1) == unlearn_nodes_cuda.unsqueeze(0)).any(dim=1)
    edge_remove_mask = src_mask | dst_mask
    
    unlearned_data.edge_index = edge_index_cuda[:, ~edge_remove_mask].cpu()
    unlearn_edges = edge_index_cuda[:, edge_remove_mask].cpu()
    
    if hasattr(data, 'train_mask'):
        unlearned_data.train_mask = data.train_mask.clone()
        unlearned_data.train_mask[unlearn_nodes.cpu()] = False
    
    return unlearned_data, unlearn_nodes.cpu(), unlearn_edges, remaining_nodes.cpu()


def create_edge_unlearning_data(data, unlearning_ratio):
    """Remove edges for edge unlearning."""
    num_edges = data.edge_index.size(1)
    num_unlearn = int(num_edges * unlearning_ratio)
    
    edge_indices = torch.randperm(num_edges)
    unlearn_edge_indices = edge_indices[:num_unlearn]
    remaining_edge_indices = edge_indices[num_unlearn:]
    
    unlearn_edges = data.edge_index[:, unlearn_edge_indices]
    remaining_edges = data.edge_index[:, remaining_edge_indices]
    
    unlearned_data = data.clone()
    unlearned_data.edge_index = remaining_edges
    
    return unlearned_data, None, unlearn_edges, remaining_edges


def create_sequential_unlearning_rounds(data, unlearning_type='edge', num_rounds=5,
                                        round_ratio=0.02, seed=42):
    """Generate consecutive disjoint unlearning requests for sequential unlearning.

    Matches Sec. 5.3 (Table IV): e.g., 5 consecutive 2% rounds removing
    cumulative 2%, 4%, 6%, 8%, 10% of training edges/nodes.

    Returns a list of dicts, one per round, each containing:
      - round_idx: 1-based round number
      - cumulative_ratio: cumulative fraction removed after this round
      - before_data: graph right before this round's request
      - after_data: graph after applying this round's request
      - unlearn_nodes / unlearn_edges: this round's incremental removal set
      - cumulative_unlearn_nodes / cumulative_unlearn_edges: all removed items so far
      - remaining_data: remaining nodes (node task) or remaining edges (edge task)
    """
    generator = torch.Generator().manual_seed(seed)
    rounds = []
    current_data = data.clone()

    if unlearning_type == 'edge':
        num_total_edges = data.edge_index.size(1)
        per_round = max(1, int(num_total_edges * round_ratio))
        perm = torch.randperm(num_total_edges, generator=generator)
        removed_mask = torch.zeros(num_total_edges, dtype=torch.bool)
        cumulative_indices = []

        for round_idx in range(1, num_rounds + 1):
            start = (round_idx - 1) * per_round
            end = min(round_idx * per_round, num_total_edges)
            if start >= num_total_edges:
                break
            round_indices = perm[start:end]
            removed_mask[round_indices] = True
            cumulative_indices.append(round_indices)

            before_data = current_data.clone()
            unlearn_edges = data.edge_index[:, round_indices]
            cumulative_unlearn_edges = data.edge_index[:, torch.cat(cumulative_indices)]
            remaining_edges = data.edge_index[:, ~removed_mask]

            after_data = current_data.clone()
            after_data.edge_index = remaining_edges
            current_data = after_data

            rounds.append({
                'round_idx': round_idx,
                'cumulative_ratio': float(removed_mask.sum().item()) / max(1, num_total_edges),
                'before_data': before_data,
                'after_data': after_data,
                'unlearn_nodes': None,
                'unlearn_edges': unlearn_edges,
                'cumulative_unlearn_nodes': None,
                'cumulative_unlearn_edges': cumulative_unlearn_edges,
                'remaining_data': remaining_edges,
            })
        return rounds

    if unlearning_type == 'node':
        num_total_nodes = data.num_nodes
        per_round = max(1, int(num_total_nodes * round_ratio))
        perm = torch.randperm(num_total_nodes, generator=generator)
        removed_node_mask = torch.zeros(num_total_nodes, dtype=torch.bool)
        cumulative_nodes = []

        for round_idx in range(1, num_rounds + 1):
            start = (round_idx - 1) * per_round
            end = min(round_idx * per_round, num_total_nodes)
            if start >= num_total_nodes:
                break
            round_nodes = perm[start:end]
            removed_node_mask[round_nodes] = True
            cumulative_nodes.append(round_nodes)

            before_data = current_data.clone()
            edge_index = before_data.edge_index
            incident_mask = torch.isin(edge_index[0], round_nodes) | torch.isin(edge_index[1], round_nodes)
            round_edges = edge_index[:, incident_mask]
            remaining_edges = edge_index[:, ~incident_mask]

            after_data = before_data.clone()
            after_data.edge_index = remaining_edges
            if hasattr(after_data, 'train_mask') and after_data.train_mask is not None:
                after_data.train_mask = after_data.train_mask.clone()
                after_data.train_mask[round_nodes] = False
            current_data = after_data

            cumulative_unlearn_nodes = torch.cat(cumulative_nodes)
            remaining_nodes = torch.nonzero(~removed_node_mask, as_tuple=False).flatten()

            rounds.append({
                'round_idx': round_idx,
                'cumulative_ratio': float(removed_node_mask.sum().item()) / max(1, num_total_nodes),
                'before_data': before_data,
                'after_data': after_data,
                'unlearn_nodes': round_nodes,
                'unlearn_edges': round_edges,
                'cumulative_unlearn_nodes': cumulative_unlearn_nodes,
                'cumulative_unlearn_edges': None,
                'remaining_data': remaining_nodes,
            })
        return rounds

    raise ValueError(f"Unsupported unlearning type: {unlearning_type}")


def negative_sampling(edge_index, num_nodes, num_neg_samples=None):
    """Generate negative edges using PyG's optimized implementation."""
    if num_neg_samples is None:
        num_neg_samples = edge_index.size(1)
    
    neg_edge_index = pyg_negative_sampling(
        edge_index=edge_index,
        num_nodes=num_nodes,
        num_neg_samples=num_neg_samples,
        method='sparse'
    )
    
    return neg_edge_index


def prepare_link_prediction_data(data):
    """Prepare edge data for link prediction with balanced positive/negative samples."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    pos_edges = data.edge_index.to(device)
    neg_edges = negative_sampling(pos_edges, data.num_nodes, pos_edges.size(1)).to(device)
    
    pos_labels = torch.ones(pos_edges.size(1), device=device)
    neg_labels = torch.zeros(neg_edges.size(1), device=device)
    
    all_edges = torch.cat([pos_edges, neg_edges], dim=1)
    all_labels = torch.cat([pos_labels, neg_labels])
    
    perm = torch.randperm(all_edges.size(1), device=device)
    all_edges = all_edges[:, perm]
    all_labels = all_labels[perm]
    
    return all_edges.cpu(), all_labels.cpu()
