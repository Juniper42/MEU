import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from data_loader import negative_sampling, prepare_link_prediction_data
from logger import get_logger

logger = get_logger(__name__)


def evaluate_node_classification(model, data, mask, device):
    """Evaluate node classification performance."""
    model.eval()
    data = data.to(device)

    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        y_true = data.y[mask].cpu().numpy()

        if y_true.ndim == 2:
            # Multi-label classification
            y_prob = torch.sigmoid(logits[mask]).cpu().numpy()
            y_pred = (y_prob > 0.5).astype(int)

            macro_f1 = f1_score(y_true, y_pred, average='macro')
            micro_f1 = f1_score(y_true, y_pred, average='micro')
            subset_acc = accuracy_score(y_true, y_pred)

            try:
                auc = roc_auc_score(y_true, y_prob, average='macro')
            except ValueError:
                auc = 0.0

            accuracy = subset_acc
        else:
            # Single-label classification
            pred = logits.argmax(dim=1)
            y_pred = pred[mask].cpu().numpy()
            y_prob = F.softmax(logits[mask], dim=1).cpu().numpy()

            accuracy = accuracy_score(y_true, y_pred)
            macro_f1 = f1_score(y_true, y_pred, average='macro')
            micro_f1 = f1_score(y_true, y_pred, average='micro')

            auc = 0.0
            num_classes = len(np.unique(y_true))
            if num_classes > 2:
                from sklearn.preprocessing import label_binarize
                y_true_bin = label_binarize(y_true, classes=range(num_classes))
                if y_true_bin.shape[1] > 1:
                    auc = roc_auc_score(y_true_bin, y_prob, average='macro', multi_class='ovr')
            elif num_classes == 2:
                auc = roc_auc_score(y_true, y_prob[:, 1])

    return {
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'micro_f1': micro_f1,
        'auc': auc
    }


def build_link_evaluation_samples(data, test_ratio=0.2, seed=42):
    """Construct shared link-prediction evaluation samples for paired runs.

    Matches Sec. 5.1.7: within each run, all methods share the same evaluation
    samples so stochastic negative sampling does not confound comparisons.
    """
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        all_edges, all_labels = prepare_link_prediction_data(data)
        num_edges = all_edges.size(1)
        test_size = max(1, int(num_edges * test_ratio))
        perm = torch.randperm(num_edges)
        test_edges = all_edges[:, perm[:test_size]]
        test_labels = all_labels[perm[:test_size]]
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
    return test_edges, test_labels


def evaluate_link_prediction(model, data, device, test_ratio=0.2,
                             eval_edges=None, eval_labels=None, seed=None):
    """Evaluate link prediction performance."""
    model.eval()
    data = data.to(device)

    if eval_edges is not None and eval_labels is not None:
        test_edges = eval_edges.to(device)
        test_labels = eval_labels.to(device)
    elif seed is not None:
        test_edges, test_labels = build_link_evaluation_samples(
            data, test_ratio=test_ratio, seed=seed
        )
        test_edges = test_edges.to(device)
        test_labels = test_labels.to(device)
    else:
        all_edges, all_labels = prepare_link_prediction_data(data)
        all_edges = all_edges.to(device)
        all_labels = all_labels.to(device)

        num_edges = all_edges.size(1)
        test_size = int(num_edges * test_ratio)
        perm = torch.randperm(num_edges, device=device)

        test_edges = all_edges[:, perm[:test_size]]
        test_labels = all_labels[perm[:test_size]]

    with torch.no_grad():
        z = model(data.x, data.edge_index)
        edge_scores = (z[test_edges[0]] * z[test_edges[1]]).sum(dim=1)
        edge_probs = torch.sigmoid(edge_scores)

        y_true = test_labels.cpu().numpy()
        y_prob = edge_probs.cpu().numpy()
        y_pred = (y_prob > 0.5).astype(int)

        accuracy = accuracy_score(y_true, y_pred)
        auc = roc_auc_score(y_true, y_prob)
        macro_f1 = f1_score(y_true, y_pred, average='macro')
        micro_f1 = f1_score(y_true, y_pred, average='micro')

    return {
        'accuracy': accuracy,
        'auc': auc,
        'macro_f1': macro_f1,
        'micro_f1': micro_f1
    }


def _extract_node_features(pred_probs):
    """
    Extract statistical features from prediction probabilities.
    Features capture model's confidence and prediction diversity.
    """
    if len(pred_probs) == 0:
        return np.empty((0, 11))

    pred_probs_cuda = pred_probs.to(pred_probs.device) if not pred_probs.is_cuda else pred_probs

    max_probs, _ = torch.max(pred_probs_cuda, dim=1)
    entropies = -torch.sum(pred_probs_cuda * torch.log(pred_probs_cuda + 1e-8), dim=1)
    mean_probs = torch.mean(pred_probs_cuda, dim=1)
    std_probs = torch.std(pred_probs_cuda, dim=1)

    max_probs = torch.clamp(max_probs, min=0.0, max=1.0)
    entropies = torch.clamp(entropies, min=0.0, max=10.0)
    mean_probs = torch.clamp(mean_probs, min=0.0, max=1.0)
    std_probs = torch.clamp(std_probs, min=0.0, max=1.0)

    top2_probs = torch.topk(pred_probs_cuda, k=2, dim=1)[0][:, 1] if pred_probs_cuda.shape[1] >= 2 else torch.zeros_like(max_probs)
    
    sorted_probs = torch.sort(pred_probs_cuda, dim=1)[0]
    q25 = sorted_probs[:, pred_probs_cuda.shape[1] // 4]
    q75 = sorted_probs[:, 3 * pred_probs_cuda.shape[1] // 4]
    iqr = q75 - q25
    prob_variance = torch.var(pred_probs_cuda, dim=1)
    max_indices = torch.argmax(pred_probs_cuda, dim=1).float() / pred_probs_cuda.shape[1]
    
    sorted_probs_norm = sorted_probs / (torch.sum(sorted_probs, dim=1, keepdim=True) + 1e-8)
    cumsum = torch.cumsum(sorted_probs_norm, dim=1)
    gini = 1 - 2 * torch.mean(cumsum, dim=1)

    features = torch.stack([
        max_probs, entropies, mean_probs, std_probs,
        top2_probs, q25, q75, iqr, prob_variance, max_indices, gini
    ], dim=1)

    features_np = features.cpu().numpy()
    features_np = np.nan_to_num(features_np, nan=0.0, posinf=1e6, neginf=-1e6)

    return features_np


def node_membership_inference_attack(target_model, data, unlearn_nodes, remaining_nodes, device, mia_seed=42):
    """
    MIA for node unlearning: train classifier to distinguish forget vs retain nodes.
    Successful forgetting -> AUC ~ 0.5 (indistinguishable).
    """
    target_model.eval()
    data = data.to(device)

    with torch.no_grad():
        target_out = F.softmax(target_model(data.x, data.edge_index), dim=1)

        unlearn_features = _extract_node_features(target_out[unlearn_nodes])
        unlearn_labels = np.zeros(len(unlearn_nodes))

        if remaining_nodes is not None and len(remaining_nodes) > 0:
            remaining_features = _extract_node_features(target_out[remaining_nodes])
            remaining_labels = np.ones(len(remaining_nodes))
            all_features = np.concatenate([unlearn_features, remaining_features])
            all_labels = np.concatenate([unlearn_labels, remaining_labels])
        else:
            all_features, all_labels = unlearn_features, unlearn_labels

        return _train_mia_classifier(all_features, all_labels, mia_seed)


def _extract_edge_features(edges, embeddings):
    """
    Extract geometric features from edge embeddings.
    Features capture structural relationship between connected nodes.
    """
    if edges.size(1) == 0:
        return np.empty((0, 9))

    u_embeddings = embeddings[edges[0]]
    v_embeddings = embeddings[edges[1]]

    dot_products = torch.sum(u_embeddings * v_embeddings, dim=1, keepdim=True)
    euclidean_dist = torch.norm(u_embeddings - v_embeddings, dim=1, keepdim=True)

    u_norm = torch.norm(u_embeddings, dim=1, keepdim=True)
    v_norm = torch.norm(v_embeddings, dim=1, keepdim=True)
    cosine_sim = dot_products / (u_norm * v_norm + 1e-8)

    u_norm_flat = u_norm.squeeze(1)
    v_norm_flat = v_norm.squeeze(1)

    manhattan_dist = torch.sum(torch.abs(u_embeddings - v_embeddings), dim=1, keepdim=True)
    diff_norm = torch.norm(u_embeddings - v_embeddings, dim=1, keepdim=True)
    norm_ratio = diff_norm / (u_norm + v_norm + 1e-8)
    angle_diff = torch.acos(torch.clamp(cosine_sim.squeeze(1), -1.0, 1.0))
    
    u_mean = torch.mean(u_embeddings, dim=1, keepdim=True)
    v_mean = torch.mean(v_embeddings, dim=1, keepdim=True)
    u_centered = u_embeddings - u_mean
    v_centered = v_embeddings - v_mean
    covariance = torch.sum(u_centered * v_centered, dim=1, keepdim=True)
    u_std = torch.std(u_embeddings, dim=1, keepdim=True)
    v_std = torch.std(v_embeddings, dim=1, keepdim=True)
    correlation = covariance / (u_std * v_std + 1e-8)

    dot_products = torch.clamp(dot_products, min=-1e6, max=1e6)
    euclidean_dist = torch.clamp(euclidean_dist, min=0.0, max=1e6)
    cosine_sim = torch.clamp(cosine_sim, min=-1.0, max=1.0)
    manhattan_dist = torch.clamp(manhattan_dist, min=0.0, max=1e6)
    norm_ratio = torch.clamp(norm_ratio, min=0.0, max=1e6)
    angle_diff = torch.clamp(angle_diff, min=0.0, max=3.14159)
    correlation = torch.clamp(correlation, min=-1.0, max=1.0)
    u_norm_flat = torch.clamp(u_norm_flat, min=0.0, max=1e6)
    v_norm_flat = torch.clamp(v_norm_flat, min=0.0, max=1e6)

    edge_features = torch.cat([
        dot_products, euclidean_dist, cosine_sim, manhattan_dist, norm_ratio,
        angle_diff.unsqueeze(1), correlation, u_norm_flat.unsqueeze(1), v_norm_flat.unsqueeze(1)
    ], dim=1)

    edge_features_np = edge_features.cpu().numpy()
    edge_features_np = np.nan_to_num(edge_features_np, nan=0.0, posinf=1e6, neginf=-1e6)

    return edge_features_np


def edge_membership_inference_attack(target_model, data, unlearn_edges, remaining_edges, device, mia_seed=42):
    """
    MIA for edge unlearning: train classifier to distinguish forget vs retain edges.
    Successful forgetting -> AUC ~ 0.5 (indistinguishable).
    """
    target_model.eval()
    data = data.to(device)

    with torch.no_grad():
        target_embeddings = target_model(data.x, data.edge_index)

        unlearn_features = _extract_edge_features(unlearn_edges.to(device), target_embeddings)
        unlearn_labels = np.zeros(unlearn_edges.size(1))

        if remaining_edges is not None and remaining_edges.size(1) > 0:
            num_sample = min(len(unlearn_labels), remaining_edges.size(1))
            generator = torch.Generator().manual_seed(mia_seed)
            sample_idx = torch.randperm(remaining_edges.size(1), generator=generator)[:num_sample]
            sampled_edges = remaining_edges[:, sample_idx]

            remaining_features = _extract_edge_features(sampled_edges.to(device), target_embeddings)
            remaining_labels = np.ones(num_sample)
            all_features = np.concatenate([unlearn_features, remaining_features])
            all_labels = np.concatenate([unlearn_labels, remaining_labels])
        else:
            all_features, all_labels = unlearn_features, unlearn_labels

        return _train_mia_classifier(all_features, all_labels, mia_seed)


def _train_mia_classifier(all_features, all_labels, random_state=42):
    """Train logistic regression classifier for MIA evaluation.

    Converts raw ROC-AUC to MI-AUC = max(AUC, 1 - AUC) as defined in Sec. 5.1.6
    (bounded below by 0.5; closer to 0.5 indicates stronger unlearning).
    """
    if len(np.unique(all_labels)) < 2 or len(all_labels) < 10:
        return {'mi_auc': 0.5, 'mia_auc': 0.5, 'mia_auc_raw': 0.5, 'mia_acc': 0.5}

    all_features = np.nan_to_num(all_features, nan=0.0, posinf=1e6, neginf=-1e6)

    if not np.all(np.isfinite(all_features)):
        logger.warning("Feature matrix contains non-finite values, returning default MIA results")
        return {'mi_auc': 0.5, 'mia_auc': 0.5, 'mia_auc_raw': 0.5, 'mia_acc': 0.5}

    X_train, X_test, y_train, y_test = train_test_split(
        all_features, all_labels, test_size=0.3, random_state=random_state, stratify=all_labels
    )

    mia_classifier = LogisticRegression(random_state=random_state, max_iter=1000)
    mia_classifier.fit(X_train, y_train)

    y_pred_proba = mia_classifier.predict_proba(X_test)[:, 1]
    y_pred = mia_classifier.predict(X_test)

    raw_auc = float(roc_auc_score(y_test, y_pred_proba))
    mi_auc = max(raw_auc, 1.0 - raw_auc)
    mia_acc = float(accuracy_score(y_test, y_pred))

    return {
        'mi_auc': mi_auc,
        'mia_auc': mi_auc,
        'mia_auc_raw': raw_auc,
        'mia_acc': mia_acc,
    }


def evaluate_model(model, data, args, device, unlearn_nodes=None, remaining_nodes=None,
                   unlearn_edges=None, remaining_edges=None, split='test',
                   eval_edges=None, eval_labels=None):
    """Comprehensive model evaluation: task performance + MIA."""
    results = {}

    if args.downstream_task == 'node':
        logger.info(f"Evaluating node classification ({split} split)...")
        mask = data.val_mask if split == 'val' else data.test_mask
        node_results = evaluate_node_classification(model, data, mask, device)
        results.update(node_results)
    else:
        logger.info(f"Evaluating link prediction ({split} split)...")
        eval_seed = args.seed if split == 'test' else args.seed + 10007
        link_results = evaluate_link_prediction(
            model,
            data,
            device,
            test_ratio=getattr(args, 'test_size', 0.2),
            eval_edges=eval_edges,
            eval_labels=eval_labels,
            seed=eval_seed,
        )
        results.update(link_results)

    logger.info("Running membership inference attack...")
    if args.unlearning_task == 'node' and unlearn_nodes is not None:
        mia_results = node_membership_inference_attack(
            model, data, unlearn_nodes, remaining_nodes, device, mia_seed=args.seed
        )
    elif args.unlearning_task == 'edge' and unlearn_edges is not None:
        mia_results = edge_membership_inference_attack(
            model, data, unlearn_edges, remaining_edges, device, mia_seed=args.seed
        )
    else:
        mia_results = {'mi_auc': 0.5, 'mia_auc': 0.5, 'mia_auc_raw': 0.5, 'mia_acc': 0.5}
    results.update(mia_results)

    return results
