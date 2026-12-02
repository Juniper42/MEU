import csv
import os
import time

import torch

from parameters import get_args
from data_loader import load_dataset, create_train_val_test_split, create_unlearning_data
from train import train_or_load_model
from evaluate import evaluate_model
from unlearning import Retrain, GNNDelete, GIF, GraphEraser, IDEA, ETR, MEGU, MEU
from unlearning import compute_adjusted_parameters
from logger import setup_logging, get_logger
from utils import (
    set_seed,
    measure_graph_data_bytes,
    measure_model_param_bytes,
    measure_optimizer_state_bytes,
    count_model_parameters,
    count_aese_parameters,
    MemoryTracker,
)
from gpu_monitor import GPUMonitor


def log_parameter_breakdown(breakdown, logger=None):
    if logger is None:
        logger = get_logger(__name__)

    ratio = breakdown.total / breakdown.base_params * 100 if breakdown.base_params else 0.0
    logger.info("")
    logger.info("=" * 70)
    logger.info("Tunable Parameters in the Unlearning Process")
    logger.info("=" * 70)
    logger.info(f"Method       : {breakdown.method}")
    logger.info(f"Base params  : {breakdown.base_params:,} ({breakdown.base_params / 1e6:.4f}M)")
    logger.info(f"Module params: {breakdown.module_params:,} ({breakdown.module_params / 1e6:.4f}M)")
    logger.info(f"Extra count  : {breakdown.extra_count}")
    logger.info(f"Adjusted     : {breakdown.total:,} ({breakdown.total / 1e6:.4f}M, {ratio:.2f}% of base)")
    logger.info("=" * 70)


def append_parameter_breakdown_to_csv(breakdown, csv_path):
    os.makedirs(os.path.dirname(csv_path) if os.path.dirname(csv_path) else '.', exist_ok=True)
    file_exists = os.path.exists(csv_path)
    fields = ['method', 'base_params', 'module_params', 'extra_count', 'total_params']
    with open(csv_path, 'a', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if not file_exists:
            writer.writeheader()
        writer.writerow(breakdown.to_dict())


def meu_log(trained_model, meu_model, logger):
    total_params = count_model_parameters(trained_model)
    aese_params = count_aese_parameters(meu_model)
    logger.info("")
    logger.info("=" * 70)
    logger.info("MEU Parameter Statistics")
    logger.info("=" * 70)
    logger.info(f"Original params: {total_params:,} ({total_params / 1e6:.4f}M)")
    logger.info(f"AESE params    : {aese_params:,} ({aese_params / 1e6:.4f}M)")
    logger.info(f"Ratio          : {aese_params / total_params * 100:.2f}%")
    logger.info("=" * 70)


def execute_meu_stages(args, unlearning_method, data, unlearned_data, trained_model,
                       unlearn_nodes, unlearn_edges, device, logger):
    start_time = time.time()
    data = data.to(device)
    unlearned_data = unlearned_data.to(device)
    trained_model = trained_model.to(device)
    trained_model.eval()
    tracker = MemoryTracker()

    tracker.start_stage('Stage 1')
    affected = unlearning_method.sample_affected_subgraph(
        data, unlearn_nodes, unlearn_edges
    )
    graph_bytes = measure_graph_data_bytes(data, unlearned_data)
    tracker.end_stage()
    tracker.record_snapshot('Stage 1', graph_bytes, 0, 0, 0)

    tracker.start_stage('Stage 2')
    proxy_matrices, energies, attribution_scales = (
        unlearning_method.compute_attribution_energy(trained_model, affected)
    )
    base_model_bytes = measure_model_param_bytes(trained_model)
    tracker.end_stage()
    tracker.record_snapshot('Stage 2', graph_bytes, base_model_bytes, 0, 0)

    tracker.start_stage('Stage 3')
    meu_model = unlearning_method.build_model(
        trained_model, proxy_matrices, attribution_scales
    )
    model_bytes = measure_model_param_bytes(meu_model)
    del proxy_matrices, energies, attribution_scales
    tracker.end_stage()
    tracker.record_snapshot('Stage 3', graph_bytes, model_bytes, 0, 0)

    tracker.start_stage('Stage 4')
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    meu_model, optimizer = unlearning_method.optimize(
        meu_model, data, unlearned_data, affected
    )
    unlearned_model = unlearning_method.create_final_model(meu_model)
    optimizer_bytes = measure_optimizer_state_bytes(optimizer)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        peak_memory = torch.cuda.max_memory_allocated(device)
    else:
        peak_memory = graph_bytes + model_bytes + optimizer_bytes
    activation_gradient_bytes = max(
        0, peak_memory - graph_bytes - model_bytes - optimizer_bytes
    )
    tracker.end_stage()
    tracker.record_snapshot(
        'Stage 4', graph_bytes, model_bytes, optimizer_bytes, activation_gradient_bytes
    )

    unlearn_time = time.time() - start_time
    logger.info(f"MEU completed in {unlearn_time:.4f}s")
    return unlearned_model, unlearn_time, tracker, meu_model


def save_results_to_csv(args, results, csv_path):
    logger = get_logger(__name__)
    row_data = {
        'model': args.model,
        'dataset': args.dataset,
        'unlearning_method': args.unlearning_method,
        'unlearning_task': args.unlearning_task,
        'unlearning_ratio': args.unlearning_ratio,
        'downstream_task': args.downstream_task,
        'test_size': args.test_size,
        'val_size': args.val_size,
        'epochs': args.epochs,
        'lr': args.lr,
        'weight_decay': args.weight_decay,
        'hidden_dim': args.hidden_dim,
        'dropout': args.dropout,
        'patience': args.patience,
        'seed': args.seed,
        'device': args.device,
        'num_heads': args.num_heads,
    }
    row_data.update(results)

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    file_exists = os.path.exists(csv_path)
    with open(csv_path, 'a', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=list(row_data.keys()))
        if not file_exists:
            writer.writeheader()
            logger.info(f"Created CSV: {csv_path}")
        writer.writerow(row_data)
        logger.info(f"Results saved to: {csv_path}")


def get_default_csv_path(args):
    filename = (
        f"{args.model}_{args.dataset}_{args.unlearning_method}_"
        f"{args.unlearning_task}_{args.unlearning_ratio}.csv"
    )
    return os.path.join(args.results_dir, filename)


UNLEARNING_METHODS = {
    'Retrain': Retrain,
    'GraphEraser': GraphEraser,
    'GNNDelete': GNNDelete,
    'GIF': GIF,
    'IDEA': IDEA,
    'ETR': ETR,
    'MEGU': MEGU,
}


def main():
    args = get_args()
    setup_logging(args.log_dir)
    logger = get_logger(__name__)
    set_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")
    os.makedirs(args.cache_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    logger.info(
        f"Experiment - Model: {args.model}, Dataset: {args.dataset}, "
        f"Method: {args.unlearning_method}"
    )
    logger.info("Loading data...")
    data, num_classes, num_features = load_dataset(args.dataset, 'data', seed=args.seed)
    data = create_train_val_test_split(
        data, args, test_size=args.test_size, val_size=args.val_size,
        seed=args.seed, use_cache=True,
    )
    logger.info(
        f"Dataset - Nodes: {data.num_nodes}, Edges: {data.num_edges}, "
        f"Features: {num_features}, Classes: {num_classes}"
    )

    trained_model = None
    if args.unlearning_method not in ['Retrain', 'GraphEraser']:
        logger.info("Training/loading model...")
        trained_model = train_or_load_model(args, data, num_classes, num_features)

    logger.info(
        f"Creating unlearning data - Task: {args.unlearning_task}, "
        f"Ratio: {args.unlearning_ratio}"
    )
    unlearned_data, unlearn_nodes, unlearn_edges, remaining_data = create_unlearning_data(
        data, args.unlearning_task, args.unlearning_ratio, seed=args.seed
    )
    if args.unlearning_task == 'node':
        remaining_nodes = remaining_data
        remaining_edges = None
        if unlearn_nodes is not None:
            logger.info(f"Unlearning nodes: {len(unlearn_nodes)}")
    else:
        remaining_nodes = None
        remaining_edges = remaining_data
        if unlearn_edges is not None:
            logger.info(f"Unlearning edges: {unlearn_edges.size(1)}")

    logger.info("Executing unlearning...")
    gpu_monitor_file_path = (
        f"results/gpu_{args.unlearning_method}_{args.model}_{args.dataset}_"
        f"{args.unlearning_task}_{args.unlearning_ratio}.csv"
    )
    with GPUMonitor(sample_interval=0.02, save_file_path=gpu_monitor_file_path) as monitor:
        if args.unlearning_method == 'MEU':
            unlearning_method = MEU(args, device)
            unlearned_model, unlearn_time, tracker, meu_model = execute_meu_stages(
                args, unlearning_method, data, unlearned_data, trained_model,
                unlearn_nodes, unlearn_edges, device, logger,
            )
            meu_log(trained_model, meu_model, logger)
            logger.info(tracker.format_output())
            csv_path_memory = f"results/memory_load_{args.model}_{args.dataset}.csv"
            tracker.save_to_csv(csv_path_memory)
            logger.info(f"Memory load saved to: {csv_path_memory}")
        elif args.unlearning_method in UNLEARNING_METHODS:
            unlearn_class = UNLEARNING_METHODS[args.unlearning_method]
            unlearning_method = unlearn_class(args, device)
            unlearned_model, unlearn_time = unlearning_method.unlearn(
                trained_model, unlearned_data, num_classes, num_features,
                unlearn_nodes=unlearn_nodes, unlearn_edges=unlearn_edges,
            )
        else:
            raise ValueError(f"Unsupported method: {args.unlearning_method}")

    gpu_load_path = os.path.join(args.results_dir, 'gpu_load_integral.csv')
    gpu_load_meta = {
        'method': args.unlearning_method,
        'model': args.model,
        'dataset': args.dataset,
        'task': args.unlearning_task,
        'ratio': args.unlearning_ratio,
    }
    gpu_load = monitor.save_load(load_path=gpu_load_path, meta=gpu_load_meta)
    logger.info("=" * 70)
    logger.info("Integrated GPU Memory Load (GB·s)")
    logger.info("=" * 70)
    logger.info(f"Samples        : {len(monitor.data)}")
    logger.info(f"Load (GB·s)    : {gpu_load:.4f}")
    logger.info(f"GPU load CSV   : {gpu_load_path}")
    logger.info("=" * 70)

    breakdown = compute_adjusted_parameters(
        args.unlearning_method,
        args,
        num_features=num_features,
        num_classes=num_classes,
        trained_model=trained_model,
    )
    log_parameter_breakdown(breakdown, logger)
    params_csv_path = os.path.join(
        args.results_dir, f"adjusted_parameters_{args.model}_{args.dataset}.csv"
    )
    append_parameter_breakdown_to_csv(breakdown, params_csv_path)
    logger.info(f"Adjusted-parameter breakdown saved to: {params_csv_path}")

    logger.info("Evaluating...")
    results = evaluate_model(
        unlearned_model,
        unlearned_data,
        args,
        device,
        unlearn_nodes=unlearn_nodes,
        remaining_nodes=remaining_nodes,
        unlearn_edges=unlearn_edges,
        remaining_edges=remaining_edges,
    )
    results.update({
        'unlearn_time': unlearn_time,
        'gpu_load_gb_s': gpu_load,
        'adjusted_params': breakdown.total,
        'adjusted_base_params': breakdown.base_params,
        'adjusted_module_params': breakdown.module_params,
        'adjusted_extra_count': breakdown.extra_count,
    })

    if args.result_path is not None and args.result_path.lower() == 'none':
        csv_path = None
    elif args.result_path is not None:
        csv_path = args.result_path
    else:
        csv_path = get_default_csv_path(args)
    if csv_path is not None:
        save_results_to_csv(args, results, csv_path)

    logger.info("=== Results ===")
    for key, value in results.items():
        if isinstance(value, float):
            logger.info(f"{key}: {value:.4f}")
        else:
            logger.info(f"{key}: {value}")
    logger.info("Done!")


if __name__ == '__main__':
    main()
