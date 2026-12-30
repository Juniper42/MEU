import torch
import torch.nn.functional as F
import torch.optim as optim
from models import GCN, SGC, GAT, GIN
import os
from logger import get_logger
from evaluate import evaluate_node_classification, evaluate_link_prediction
from data_loader import prepare_link_prediction_data
from torch_geometric.loader import NeighborLoader

logger = get_logger(__name__)

VALIDATION_FREQUENCY = 10
LOGGING_FREQUENCY = 50


def create_data_loader(data, args, train_mask=None):
    """Create neighbor sampler for batch training."""
    if not args.use_batch_training:
        return None

    logger.info(f"Using neighbor sampling with sizes: {args.num_neighbors}")

    if isinstance(args.num_neighbors, int):
        num_neighbors = [args.num_neighbors] * args.num_layers
    else:
        num_neighbors = args.num_neighbors
        while len(num_neighbors) < args.num_layers:
            num_neighbors.append(num_neighbors[-1])

    if train_mask is not None:
        train_indices = train_mask.nonzero(as_tuple=True)[0]
    else:
        train_indices = data.train_mask.nonzero(as_tuple=True)[0]

    loader = NeighborLoader(
        data,
        num_neighbors=num_neighbors,
        batch_size=args.batch_size,
        input_nodes=train_indices,
        shuffle=True,
        num_workers=args.num_workers,
        persistent_workers=True if args.num_workers > 0 else False,
    )
    return loader


def get_model(model_name, input_dim, hidden_dim, num_classes, args):
    """Factory function to create GNN models."""
    if args.downstream_task == 'link':
        output_dim = args.hidden_dim
    else:
        output_dim = num_classes

    model_map = {
        'GCN': GCN,
        'SGC': SGC,
        'GAT': GAT,
        'GIN': GIN,
    }
    
    ModelClass = model_map.get(model_name)
    if ModelClass is None:
        raise ValueError(f"Unsupported model: {model_name}")
    
    if model_name == 'GAT':
        return ModelClass(
            input_dim, hidden_dim, output_dim, num_layers=args.num_layers,
            dropout=args.dropout, num_heads=args.num_heads,
        )
    if model_name == 'SGC':
        return ModelClass(
            input_dim, hidden_dim, output_dim, num_layers=args.num_layers,
            dropout=args.dropout, K=args.num_layers,
        )
    return ModelClass(
        input_dim, hidden_dim, output_dim,
        num_layers=args.num_layers, dropout=args.dropout,
    )


def train_model(model, data, val_data, test_mask, args, train_mask=None):
    """Train GNN model with early stopping."""
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    data = data.to(device)
    val_data = val_data.to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_acc = 0.0
    patience_counter = 0
    best_model_state = None

    if train_mask is not None:
        data.train_mask = train_mask

    train_loader = create_data_loader(data, args, train_mask)

    precomputed_link_data = None
    if args.downstream_task == 'link':
        logger.info("Precomputing link prediction data...")
        train_edges, train_labels = prepare_link_prediction_data(data)
        precomputed_link_data = (train_edges.to(device), train_labels.to(device))
        logger.info(f"Precomputed: {(train_labels == 1).sum().item()} positive, {(train_labels == 0).sum().item()} negative edges")

    logger.info(f"Training {args.model}, train nodes: {data.train_mask.sum().item()}...")
    if args.use_batch_training:
        logger.info(f"Batch training enabled, batch size: {args.batch_size}")

    for epoch in range(args.epochs):
        if args.use_batch_training and train_loader is not None:
            epoch_loss = 0.0
            num_batches = 0
            for batch_data in train_loader:
                batch_data = batch_data.to(device)
                batch_loss = train_batch(model, batch_data, optimizer, device, args, precomputed_link_data)
                epoch_loss += batch_loss
                num_batches += 1
            loss = epoch_loss / num_batches if num_batches > 0 else 0.0
        else:
            loss = train_epoch(model, data, optimizer, device, args, precomputed_link_data)

        if epoch % VALIDATION_FREQUENCY == 0 or epoch == args.epochs - 1:
            model.eval()
            with torch.no_grad():
                if args.downstream_task == 'node':
                    val_results = evaluate_node_classification(model, val_data, val_data.val_mask, device)
                    val_acc = val_results['accuracy']
                else:
                    val_results = evaluate_link_prediction(model, val_data, device)
                    val_acc = val_results['accuracy']

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                best_model_state = model.state_dict().copy()
                if epoch % LOGGING_FREQUENCY == 0:
                    logger.info(f"Epoch {epoch}: New best val accuracy: {val_acc:.4f}")
            else:
                patience_counter += 1

            if patience_counter >= args.patience:
                logger.info(f"Early stopping at epoch {epoch}, best accuracy: {best_val_acc:.4f}")
                break

        if epoch % LOGGING_FREQUENCY == 0:
            logger.info(f"Epoch {epoch}, Loss: {loss:.4f}")

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        logger.info(f"Restored best model with accuracy: {best_val_acc:.4f}")

    logger.info("Training complete")
    return model


def save_model(model, model_path):
    """Save model weights."""
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    torch.save(model.state_dict(), model_path)
    logger.info(f"Model saved to: {model_path}")


def load_model(model, model_path, device):
    """Load model weights."""
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        logger.info(f"Model loaded from: {model_path}")
        return True
    return False


def get_model_path(args):
    """Generate model checkpoint path."""
    sub_ratio = getattr(args, 'subgraph_ratio', 1.0)
    sub_suffix = f"_sub{sub_ratio}" if sub_ratio is not None and sub_ratio < 1.0 else ""
    filename = (
        f"{args.model}_{args.dataset}_L{args.num_layers}_{args.hidden_dim}_"
        f"{args.lr}_{args.dropout}_{args.downstream_task}_seed{args.seed}{sub_suffix}.pth"
    )
    return os.path.join(args.cache_dir, filename)


def train_batch(model, batch_data, optimizer, device, args, precomputed_link_data=None):
    """Single batch training step."""
    model.train()
    optimizer.zero_grad()

    if args.downstream_task == 'node':
        out = model(batch_data.x, batch_data.edge_index)
        loss = F.cross_entropy(out[:batch_data.batch_size], batch_data.y[:batch_data.batch_size])
    else:
        embeddings = model(batch_data.x, batch_data.edge_index)
        batch_size = batch_data.batch_size

        num_pos_edges = min(500, batch_size * (batch_size - 1) // 4)

        src_nodes = torch.randint(0, batch_size, (num_pos_edges,), device=device)
        dst_nodes = torch.randint(0, batch_size, (num_pos_edges,), device=device)

        self_loop_mask = (src_nodes == dst_nodes)
        while self_loop_mask.any():
            dst_nodes[self_loop_mask] = torch.randint(0, batch_size, (self_loop_mask.sum(),), device=device)
            self_loop_mask = (src_nodes == dst_nodes)

        pos_edges = torch.stack([src_nodes, dst_nodes], dim=0)
        pos_scores = (embeddings[pos_edges[0]] * embeddings[pos_edges[1]]).sum(dim=1)

        neg_dst_nodes = dst_nodes[torch.randperm(num_pos_edges, device=device)]
        neg_edges = torch.stack([src_nodes, neg_dst_nodes], dim=0)
        neg_scores = (embeddings[neg_edges[0]] * embeddings[neg_edges[1]]).sum(dim=1)

        all_scores = torch.cat([pos_scores, neg_scores])
        all_labels = torch.cat([torch.ones(num_pos_edges, device=device),
                               torch.zeros(num_pos_edges, device=device)])

        loss = F.binary_cross_entropy_with_logits(all_scores, all_labels)

    loss.backward()
    optimizer.step()
    return loss.item()


def train_epoch(model, data, optimizer, device, args, precomputed_link_data=None):
    """Single epoch training step."""
    model.train()
    optimizer.zero_grad()

    if args.downstream_task == 'node':
        out = model(data.x, data.edge_index)
        if data.y.ndim == 2:
            loss = F.binary_cross_entropy_with_logits(out[data.train_mask], data.y[data.train_mask])
        else:
            loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
    else:
        embeddings = model(data.x, data.edge_index)
        train_edges, train_labels = precomputed_link_data

        num_train_edges = train_edges.size(1)
        perm = torch.randperm(train_edges.size(1), device=device)
        selected_edges = train_edges[:, perm[:num_train_edges]]
        selected_labels = train_labels[perm[:num_train_edges]]

        edge_scores = (embeddings[selected_edges[0]] * embeddings[selected_edges[1]]).sum(dim=1)
        loss = F.binary_cross_entropy_with_logits(edge_scores, selected_labels.float())

    loss.backward()
    optimizer.step()
    return loss.item()


def train_or_load_model(args, data, num_classes, num_features):
    """Load cached model or train new model."""
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    model = get_model(args.model, num_features, args.hidden_dim, num_classes, args)
    model_path = get_model_path(args)
    
    if load_model(model, model_path, device):
        model = model.to(device)
        return model
    
    logger.info("No cached model found, training new model...")
    model = train_model(model, data, data, data.test_mask, args)
    
    save_model(model, model_path)
    
    return model
