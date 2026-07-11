import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
import numpy as np
import os
import sys
import gc
import csv

from parameters import get_args
from data_loader import load_dataset, create_train_val_test_split, create_unlearning_data
from train import train_or_load_model
from logger import setup_logging, get_logger
from unlearning.LightGU import LightGU, LightGUGNNModel, DoRAModule
from utils import (
    set_seed, b2mb, b2gb,
    measure_graph_data_bytes, measure_model_param_bytes,
    measure_optimizer_state_bytes, count_model_parameters, count_dora_parameters,
    MemoryTracker
)


def main():
    dataset_name = os.environ.get('PROFILE_DATASET', 'Reddit')

    sys.argv = [
        'profile_memory.py',
        '--dataset', dataset_name,
        '--model', 'GCN',
        '--unlearning_method', 'LightGU',
        '--downstream_task', 'node',
        '--unlearning_task', 'node',
        '--unlearning_ratio', '0.05',
        '--result_path', 'None',
    ]

    args = get_args()
    log_file = setup_logging(args.log_dir)
    logger = get_logger(__name__)
    set_seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")
    logger.info(f"GPU: {torch.cuda.get_device_name()}")
    total_gpu_mem = torch.cuda.get_device_properties(0).total_memory
    logger.info(f"GPU Memory: {b2gb(total_gpu_mem):.2f} GB")

    os.makedirs(args.cache_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    gc.collect()

    logger.info("Loading data...")
    data, num_classes, num_features = load_dataset(args.dataset, 'data', seed=args.seed)
    data = create_train_val_test_split(
        data, args, test_size=args.test_size, val_size=args.val_size,
        seed=args.seed, use_cache=True
    )
    logger.info(f"Dataset - Nodes: {data.num_nodes}, Edges: {data.num_edges}, "
                f"Features: {num_features}, Classes: {num_classes}")

    logger.info("Training/loading model...")
    trained_model = train_or_load_model(args, data, num_classes, num_features)

    logger.info(f"\n{'='*80}")
    logger.info(f"LightGU Memory Profiling ({args.dataset})")
    logger.info(f"{'='*80}")

    tracker = MemoryTracker()
    data = data.to(device)
    trained_model.eval()
    for param in trained_model.parameters():
        param.requires_grad = False

    # Stage 1: K-hop extraction
    tracker.start_stage('Stage 1')
    logger.info(f"\n{'='*60}")
    logger.info("Stage 1: K-hop extraction")
    logger.info(f"{'='*60}")

    logger.info("Creating unlearning data...")
    unlearned_data, unlearn_nodes, unlearn_edges, remaining_data = create_unlearning_data(
        data, args.unlearning_task, args.unlearning_ratio, seed=args.seed
    )
    unlearned_data = unlearned_data.to(device)

    graph_bytes_s1 = measure_graph_data_bytes(data, unlearned_data)
    logger.info(f"Graph data: {b2mb(graph_bytes_s1):.2f} MB")

    forget_nodes = unlearn_nodes.to(device) if unlearn_nodes is not None else torch.unique(unlearn_edges.flatten()).to(device)
    lightgu = LightGU(args, device)
    influence_region = lightgu.compute_k_hop_influence_region(
        forget_nodes, data.edge_index, data.num_nodes
    )

    tracker.end_stage()
    tracker.record_snapshot('Stage 1', graph_bytes_s1, 0, 0, 0)
    logger.info(f"Stage 1 completed in {tracker.stage_times['Stage 1']:.2f}s")

    # Stage 2: Attribution energy computation
    tracker.start_stage('Stage 2')
    logger.info(f"\n{'='*60}")
    logger.info("Stage 2: Attribution energy computation")
    logger.info(f"{'='*60}")

    influence_scores = lightgu.measure_layer_influence(
        trained_model, data, forget_nodes, influence_region
    )
    ranks = lightgu.adaptive_rank_assignment(influence_scores)

    lightgu_model = LightGUGNNModel(
        trained_model, forget_nodes, args.lightgu_k_hop, args
    ).to(device)
    lightgu.update_dora_ranks(lightgu_model, ranks)

    model_bytes_s2 = measure_model_param_bytes(lightgu_model)
    logger.info(f"Model params: {b2mb(model_bytes_s2):.2f} MB")

    tracker.end_stage()
    tracker.record_snapshot('Stage 2', graph_bytes_s1, model_bytes_s2, 0, 0)
    logger.info(f"Stage 2 completed in {tracker.stage_times['Stage 2']:.2f}s")

    # Stage 3: Subspace construction
    tracker.start_stage('Stage 3')
    logger.info(f"\n{'='*60}")
    logger.info("Stage 3: Subspace construction")
    logger.info(f"{'='*60}")

    opt_params = []
    for dm in lightgu_model.dora_modules:
        if dm is not None:
            opt_params.extend(dm.parameters())
    optimizer = Adam(opt_params, lr=args.lightgu_lr)

    remaining_nodes = torch.arange(data.num_nodes, device=device)
    remaining_nodes = remaining_nodes[~torch.isin(remaining_nodes, forget_nodes)]
    sampled_data = lightgu.sample_training_data(
        data, forget_nodes, influence_region, remaining_nodes
    )
    logger.info(f"Sampled data - Forget: {len(sampled_data['forget_set'])}, "
               f"Boundary: {len(sampled_data['boundary_set'])}, "
               f"Retain: {len(sampled_data['retain_set'])}")

    total_params = count_model_parameters(trained_model)
    dora_params = count_dora_parameters(lightgu_model)
    logger.info(f"Original params: {total_params:,} ({total_params/1e6:.4f}M)")
    logger.info(f"DoRA params: {dora_params:,} ({dora_params/1e6:.4f}M)")
    logger.info(f"Ratio: {dora_params/total_params*100:.2f}%")

    tracker.end_stage()
    tracker.record_snapshot('Stage 3', graph_bytes_s1, model_bytes_s2, 0, 0)
    logger.info(f"Stage 3 completed in {tracker.stage_times['Stage 3']:.2f}s")

    # Stage 4: Coefficient update
    tracker.start_stage('Stage 4')
    logger.info(f"\n{'='*60}")
    logger.info("Stage 4: Coefficient update")
    logger.info(f"{'='*60}")

    lightgu_model.train()
    optimizer.zero_grad()
    loss, _ = lightgu.compute_losses(lightgu_model, data, sampled_data, trained_model)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    for p in lightgu_model.parameters():
        p.grad = None
    torch.cuda.synchronize()

    optim_bytes = measure_optimizer_state_bytes(optimizer)
    logger.info(f"Optimizer state: {b2mb(optim_bytes):.2f} MB")
    logger.info(f"Model+Optimizer: {b2mb(model_bytes_s2 + optim_bytes):.2f} MB")

    records = []
    for epoch in range(args.lightgu_epochs):
        lightgu_model.train()
        optimizer.zero_grad()
        for p in lightgu_model.parameters():
            p.grad = None
        torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats()

        total_loss, loss_components = lightgu.compute_losses(
            lightgu_model, data, sampled_data, trained_model
        )
        torch.cuda.synchronize()
        peak_after_forward = torch.cuda.max_memory_allocated()

        total_loss.backward()
        torch.cuda.synchronize()
        peak_after_backward = torch.cuda.max_memory_allocated()

        optimizer.step()
        torch.cuda.synchronize()
        peak_after_step = torch.cuda.max_memory_allocated()

        epoch_peak_allocated = peak_after_step
        epoch_reserved = torch.cuda.memory_reserved()

        model_optim = model_bytes_s2 + optim_bytes
        act_grad_peak = max(0, epoch_peak_allocated - graph_bytes_s1 - model_optim)

        record = {
            'epoch': epoch + 1,
            'graph_data_mb': b2mb(graph_bytes_s1),
            'model_optim_mb': b2mb(model_optim),
            'act_grad_peak_mb': b2mb(act_grad_peak),
            'peak_allocated_mb': b2mb(epoch_peak_allocated),
            'reserved_mb': b2mb(epoch_reserved),
            'loss': loss_components['total'],
        }
        records.append(record)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            logger.info(f"Epoch {epoch+1}/{args.lightgu_epochs}  Loss={loss_components['total']:.4f}  "
                       f"Peak={b2mb(epoch_peak_allocated):.2f}MB")

    tracker.end_stage()

    avg_act_grad = np.mean([r['act_grad_peak_mb'] for r in records]) * (1024**2)
    tracker.record_snapshot('Stage 4', graph_bytes_s1, model_bytes_s2, optim_bytes, avg_act_grad)
    logger.info(f"Stage 4 completed in {tracker.stage_times['Stage 4']:.2f}s")

    # Summary
    logger.info(f"\n\n{'='*130}")
    logger.info("tb:parameters - Parameter Statistics")
    logger.info(f"{'='*130}")
    logger.info(f"Original params: {total_params:,} ({total_params/1e6:.4f}M)")
    logger.info(f"LightGU params: {dora_params:,} ({dora_params/1e6:.4f}M)")
    logger.info(f"Ratio: {dora_params/total_params*100:.2f}%")

    logger.info(f"\n{'='*130}")
    logger.info("tb:memory_load - Cumulative Memory Load by Stage")
    logger.info(f"{'='*130}")
    logger.info(tracker.format_latex_table())

    stage_csv_path = f"results/memory_load_stages_{args.model}_{args.dataset}.csv"
    tracker.save_to_csv(stage_csv_path)
    logger.info(f"Stage data saved to: {stage_csv_path}")

    epoch_csv_path = f"results/memory_distribution_LightGU_{args.model}_{args.dataset}.csv"
    os.makedirs("results", exist_ok=True)
    with open(epoch_csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    logger.info(f"Epoch data saved to: {epoch_csv_path}")

    mem_reserved = torch.cuda.memory_reserved()
    mem_allocated = torch.cuda.memory_allocated()
    logger.info(f"\nFinal state:")
    logger.info(f"  memory_allocated = {b2mb(mem_allocated):.2f} MB")
    logger.info(f"  memory_reserved = {b2mb(mem_reserved):.2f} MB")


if __name__ == "__main__":
    main()
