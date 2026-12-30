import argparse
import copy
import gc
import os

import torch

from data_loader import create_train_val_test_split, create_unlearning_data, load_dataset
from gpu_monitor import GPUMonitor
from logger import get_logger, setup_logging
from main import execute_meu_stages, meu_log
from parameters import build_parser
from train import train_or_load_model
from unlearning import ETR, MEU, TCGU
from utils import StageMemoryProfiler, b2gb, set_seed


def parse_profile_args():
    parser = build_parser()
    parser.add_argument(
        '--profile_methods',
        type=str,
        nargs='+',
        default=['ETR', 'TCGU', 'MEU'],
        choices=['MEU', 'ETR', 'TCGU'],
        help='Methods to profile stage-by-stage (Sec. 5.4, Table V)',
    )
    parser.add_argument(
        '--sample_interval',
        type=float,
        default=0.02,
        help='GPUMonitor polling interval in seconds',
    )
    # Apply paper RQ3 defaults (GAT on Reddit, 10% edge unlearning) unless overridden.
    parser.set_defaults(
        dataset=os.environ.get('PROFILE_DATASET', 'Reddit'),
        model=os.environ.get('PROFILE_MODEL', 'GAT'),
        downstream_task=os.environ.get('PROFILE_DOWNSTREAM_TASK', 'link'),
        unlearning_task=os.environ.get('PROFILE_UNLEARNING_TASK', 'edge'),
        unlearning_ratio=float(os.environ.get('PROFILE_UNLEARNING_RATIO', '0.1')),
        result_path='None',
    )
    return parser.parse_args()


def _cleanup_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def profile_single_method(method_name, args, data, unlearned_data, trained_model,
                          num_classes, num_features, unlearn_nodes, unlearn_edges,
                          device, logger, floor_gb):
    trace_path = os.path.join(
        args.results_dir,
        f"profile_trace_{method_name}_{args.model}_{args.dataset}_seed{args.seed}.csv",
    )

    if method_name == 'MEU':
        unlearning_method = MEU(args, device)
        with GPUMonitor(sample_interval=args.sample_interval, save_file_path=trace_path) as monitor:
            _, unlearn_time, tracker, meu_model = execute_meu_stages(
                args,
                unlearning_method,
                data,
                unlearned_data,
                copy.deepcopy(trained_model),
                unlearn_nodes,
                unlearn_edges,
                device,
                logger,
                gpu_monitor=monitor,
            )
        meu_log(trained_model, meu_model, logger)
        stage_rows = monitor.get_stage_profiles(floor_gb=floor_gb)
        return stage_rows, unlearn_time, tracker

    if method_name == 'ETR':
        unlearning_method = ETR(args, device)
        with GPUMonitor(sample_interval=args.sample_interval, save_file_path=trace_path) as monitor:
            _, unlearn_time = unlearning_method.unlearn(
                copy.deepcopy(trained_model),
                data,
                num_classes,
                num_features,
                unlearn_nodes=unlearn_nodes,
                unlearn_edges=unlearn_edges,
                unlearned_data=unlearned_data,
                stage_callback=monitor.stage_callback,
            )
        stage_rows = monitor.get_stage_profiles(floor_gb=floor_gb)
        return stage_rows, unlearn_time, None

    if method_name == 'TCGU':
        unlearning_method = TCGU(args, device)
        # Table V excludes one-time pre-condensation from request-time Load.
        condensed_data = unlearning_method.precondense(
            trained_model, data, use_cache=True
        )
        _cleanup_cuda()
        with GPUMonitor(sample_interval=args.sample_interval, save_file_path=trace_path) as monitor:
            _, unlearn_time = unlearning_method.unlearn(
                copy.deepcopy(trained_model),
                unlearned_data,
                num_classes,
                num_features,
                unlearn_nodes=unlearn_nodes,
                unlearn_edges=unlearn_edges,
                original_data=data,
                condensed_data=condensed_data,
                stage_callback=monitor.stage_callback,
            )
        stage_rows = monitor.get_stage_profiles(floor_gb=floor_gb)
        return stage_rows, unlearn_time, None

    raise ValueError(f"Unsupported profiling method: {method_name}")


def main():
    args = parse_profile_args()
    setup_logging(args.log_dir)
    logger = get_logger(__name__)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")
    if device.type == 'cuda':
        logger.info(f"GPU: {torch.cuda.get_device_name(device)}")
        total_memory = torch.cuda.get_device_properties(device).total_memory
        logger.info(f"GPU memory: {b2gb(total_memory):.2f} GB")

    os.makedirs(args.cache_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    num_runs = max(1, int(getattr(args, 'num_runs', 1)))
    base_seed = int(args.seed)
    profiler = StageMemoryProfiler()
    last_meu_tracker = None

    for run_idx in range(num_runs):
        run_args = copy.deepcopy(args)
        run_args.seed = base_seed + run_idx
        set_seed(run_args.seed)
        _cleanup_cuda()

        logger.info(
            f"=== Stage Memory Profiling Run {run_idx + 1}/{num_runs} "
            f"(seed={run_args.seed}, {run_args.model}/{run_args.dataset}) ==="
        )
        data, num_classes, num_features = load_dataset(
            run_args.dataset, 'data', seed=run_args.seed,
            subgraph_ratio=getattr(run_args, 'subgraph_ratio', 1.0),
        )
        data = create_train_val_test_split(
            data, run_args, test_size=run_args.test_size, val_size=run_args.val_size,
            seed=run_args.seed, use_cache=True,
        )
        trained_model = train_or_load_model(run_args, data, num_classes, num_features)
        unlearned_data, unlearn_nodes, unlearn_edges, _ = create_unlearning_data(
            data, run_args.unlearning_task, run_args.unlearning_ratio, seed=run_args.seed
        )

        # Keep shared resident data on device to measure shared memory floor M_0 (Sec. 5.4).
        data_dev = data.to(device)
        unlearned_dev = unlearned_data.to(device)
        unlearn_nodes_dev = unlearn_nodes.to(device) if unlearn_nodes is not None else None
        unlearn_edges_dev = unlearn_edges.to(device) if unlearn_edges is not None else None
        trained_model_dev = trained_model.to(device)
        trained_model_dev.eval()
        _cleanup_cuda()
        floor_gb = GPUMonitor.measure_memory_floor()
        logger.info(f"Measured shared GPU memory floor M_0 = {floor_gb:.4f} GB")

        for method_name in run_args.profile_methods:
            logger.info(f"Profiling {method_name} ({run_args.model}/{run_args.dataset})...")
            stage_rows, unlearn_time, tracker = profile_single_method(
                method_name,
                run_args,
                data_dev,
                unlearned_dev,
                trained_model_dev,
                num_classes,
                num_features,
                unlearn_nodes_dev,
                unlearn_edges_dev,
                device,
                logger,
                floor_gb,
            )
            profiler.add_run(method_name, stage_rows, floor_gb=floor_gb)
            if tracker is not None:
                last_meu_tracker = tracker
            logger.info(f"{method_name} total elapsed time: {unlearn_time:.4f}s")
            _cleanup_cuda()

    logger.info(profiler.format_output())
    logger.info(profiler.format_latex_table())

    stage_csv_path = os.path.join(
        args.results_dir,
        f"memory_stage_profile_{args.model}_{args.dataset}.csv",
    )
    profiler.save_to_csv(stage_csv_path)
    logger.info(f"Stage profile CSV saved to: {stage_csv_path}")

    if last_meu_tracker is not None:
        comp_csv_path = os.path.join(
            args.results_dir,
            f"memory_load_stages_MEU_{args.model}_{args.dataset}.csv",
        )
        last_meu_tracker.save_to_csv(comp_csv_path)
        logger.info(f"MEU component breakdown CSV saved to: {comp_csv_path}")


if __name__ == '__main__':
    main()
