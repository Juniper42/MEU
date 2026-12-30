"""Offline analysis of layer-wise heterogeneity in gradient discrepancy (Sec. 1, Fig. 1).

Reproduces the offline analysis comparing:
  1. Original trained GNN vs. Oracle GNN (retrained without forgotten data):
     forms per-layer gradient discrepancy matrix G^(l) over affected nodes,
     computes relative attribution energy ||G^(l)||_F^2 / ||Z^(l)||_F^2,
     cumulative singular energy ratios, and r_{90%}.
  2. Noise control: gradient discrepancy between two original GNNs trained on
     the full graph with independent random seeds.
"""

import copy
import csv
import os

import torch
from torch_geometric.utils import negative_sampling

from data_loader import create_train_val_test_split, create_unlearning_data, load_dataset
from logger import get_logger, setup_logging
from parameters import build_parser
from train import get_model, train_model, train_or_load_model
from unlearning.MEU import MEU, _forward_gnn
from utils import set_seed


def parse_analysis_args():
    parser = build_parser()
    parser.add_argument(
        '--control_seed',
        type=int,
        default=142,
        help='Independent random seed for the full-graph noise control model',
    )
    parser.add_argument(
        '--energy_threshold',
        type=float,
        default=0.90,
        help='Cumulative energy threshold for r_{90%} (default: 0.90)',
    )
    parser.set_defaults(
        dataset='DBLP',
        model='GCN',
        num_layers=5,
        hidden_dim=256,
        downstream_task='link',
        unlearning_task='edge',
        unlearning_ratio=0.1,
        meu_neighbor_sample_size=-1,
    )
    return parser.parse_args()


def _preactivation_gradients_and_reps(model, affected, args, device, neg_edges=None):
    """Compute layer preactivations Z^(l) and task-loss gradients dL/dZ^(l) on affected subgraph."""
    model = model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = True

    output, preactivations = _forward_gnn(
        model, affected.x, affected.edge_index, capture_preactivations=True
    )

    if args.downstream_task == 'node':
        if affected.y.ndim == 2:
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                output, affected.y.float(), reduction='sum'
            )
        else:
            loss = torch.nn.functional.cross_entropy(
                output, affected.y.long(), reduction='sum'
            )
    else:
        pos_edges = affected.edge_index
        if neg_edges is None:
            neg_edges = negative_sampling(
                pos_edges,
                num_nodes=affected.num_nodes,
                num_neg_samples=pos_edges.size(1),
            )
        edges = torch.cat([pos_edges, neg_edges], dim=1)
        labels = torch.cat([
            torch.ones(pos_edges.size(1), device=device),
            torch.zeros(neg_edges.size(1), device=device),
        ])
        scores = (output[edges[0]] * output[edges[1]]).sum(dim=1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            scores, labels, reduction='sum'
        )

    gradients = torch.autograd.grad(loss, preactivations, allow_unused=True)

    grad_matrices = []
    rep_energies = []
    for gradient, preact in zip(gradients, preactivations):
        if gradient is None:
            gradient = torch.zeros_like(preact)
        # Column-wise stacking: shape [d^(l), |V_aff|]
        grad_matrices.append(gradient.detach().transpose(0, 1).contiguous())
        rep_energies.append(float(preact.detach().square().sum().item()))

    for parameter in model.parameters():
        parameter.requires_grad = False
        parameter.grad = None

    return grad_matrices, rep_energies, neg_edges


def _spectrum_stats(matrix, threshold=0.90):
    """Compute Frobenius energy, cumulative singular energy ratios, and r_{90%}."""
    singular_values = torch.linalg.svdvals(matrix)
    sq_sv = singular_values.square()
    total_energy = float(sq_sv.sum().item())
    if total_energy <= 0.0:
        cum_ratios = [1.0] * len(singular_values)
        return 0.0, cum_ratios, 1
    cum_ratios = (torch.cumsum(sq_sv, dim=0) / total_energy).cpu().tolist()
    r_thresh = len(cum_ratios)
    for idx, val in enumerate(cum_ratios, start=1):
        if val >= threshold:
            r_thresh = idx
            break
    return total_energy, cum_ratios, r_thresh


def main():
    args = parse_analysis_args()
    setup_logging(args.log_dir)
    logger = get_logger(__name__)
    set_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.cache_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    logger.info(
        f"Offline Layer-wise Heterogeneity Analysis: "
        f"{args.model} (L={args.num_layers}, d={args.hidden_dim}) on {args.dataset}"
    )

    data, num_classes, num_features = load_dataset(
        args.dataset, 'data', seed=args.seed,
        subgraph_ratio=getattr(args, 'subgraph_ratio', 1.0),
    )
    data = create_train_val_test_split(
        data, args, test_size=args.test_size, val_size=args.val_size,
        seed=args.seed, use_cache=True,
    )
    unlearned_data, unlearn_nodes, unlearn_edges, _ = create_unlearning_data(
        data, args.unlearning_task, args.unlearning_ratio, seed=args.seed
    )

    # 1. Original trained GNN on full graph G.
    logger.info("Training/loading original model on full graph...")
    original_model = train_or_load_model(args, data, num_classes, num_features)

    # 2. Oracle GNN retrained from scratch on G_r.
    logger.info("Training oracle model (retrained without forgotten data)...")
    set_seed(args.seed)
    oracle_model = get_model(
        args.model, num_features, args.hidden_dim, num_classes, args
    )
    oracle_model = train_model(
        oracle_model, unlearned_data, unlearned_data, unlearned_data.test_mask, args
    )

    # 3. Noise control model trained on full graph G with independent random seed.
    logger.info(f"Training/loading noise control model (seed={args.control_seed})...")
    ctrl_args = copy.deepcopy(args)
    ctrl_args.seed = args.control_seed
    set_seed(ctrl_args.seed)
    control_model = train_or_load_model(ctrl_args, data, num_classes, num_features)

    # Sample affected subgraph (all affected nodes in K-hop neighborhood by default).
    meu_helper = MEU(args, device)
    affected = meu_helper.sample_affected_subgraph(data, unlearn_nodes, unlearn_edges)

    # Use shared negative edges across all three models so discrepancies are clean.
    set_seed(args.seed)
    orig_grads, orig_rep_energies, shared_neg_edges = _preactivation_gradients_and_reps(
        original_model, affected, args, device, neg_edges=None
    )
    oracle_grads, _, _ = _preactivation_gradients_and_reps(
        oracle_model, affected, args, device, neg_edges=shared_neg_edges
    )
    ctrl_grads, _, _ = _preactivation_gradients_and_reps(
        control_model, affected, args, device, neg_edges=shared_neg_edges
    )

    summary_rows = []
    curve_rows = []

    logger.info("")
    logger.info("=" * 96)
    logger.info(
        f"{'Layer':<8} {'Rel. Energy (Discrep.)':>24} {'Rel. Energy (Noise)':>22} "
        f"{'r_90% (Discrep.)':>18} {'r_90% (Noise)':>16}"
    )
    logger.info("-" * 96)

    for layer_idx, (g_orig, g_oracle, g_ctrl, z_energy) in enumerate(
        zip(orig_grads, oracle_grads, ctrl_grads, orig_rep_energies), start=1
    ):
        discrepancy = g_orig - g_oracle
        noise_discrepancy = g_orig - g_ctrl

        disc_energy, disc_curve, disc_r90 = _spectrum_stats(
            discrepancy, threshold=args.energy_threshold
        )
        ctrl_energy, ctrl_curve, ctrl_r90 = _spectrum_stats(
            noise_discrepancy, threshold=args.energy_threshold
        )

        denom = max(z_energy, 1e-12)
        rel_disc_energy = disc_energy / denom
        rel_ctrl_energy = ctrl_energy / denom

        summary_rows.append({
            'layer': layer_idx,
            'attribution_energy': disc_energy,
            'noise_energy': ctrl_energy,
            'representation_energy': z_energy,
            'relative_attribution_energy': rel_disc_energy,
            'relative_noise_energy': rel_ctrl_energy,
            'r90_discrepancy': disc_r90,
            'r90_noise_control': ctrl_r90,
            'r90_ratio_noise_to_disc': ctrl_r90 / max(1, disc_r90),
        })

        max_k = max(len(disc_curve), len(ctrl_curve))
        for k in range(1, max_k + 1):
            curve_rows.append({
                'layer': layer_idx,
                'rank_k': k,
                'cum_energy_discrepancy': disc_curve[k - 1] if k <= len(disc_curve) else 1.0,
                'cum_energy_noise_control': ctrl_curve[k - 1] if k <= len(ctrl_curve) else 1.0,
            })

        logger.info(
            f"Layer {layer_idx:<2} {rel_disc_energy:>24.6e} {rel_ctrl_energy:>22.6e} "
            f"{disc_r90:>18d} {ctrl_r90:>16d}"
        )

    logger.info("=" * 96)

    energy_csv = os.path.join(
        args.results_dir, f"heterogeneity_layer_energy_{args.model}_{args.dataset}.csv"
    )
    with open(energy_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    curve_csv = os.path.join(
        args.results_dir, f"heterogeneity_energy_concentration_{args.model}_{args.dataset}.csv"
    )
    with open(curve_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(curve_rows[0].keys()))
        writer.writeheader()
        writer.writerows(curve_rows)

    logger.info(f"Layer energy summary saved to: {energy_csv}")
    logger.info(f"Energy concentration curves saved to: {curve_csv}")


if __name__ == '__main__':
    main()
