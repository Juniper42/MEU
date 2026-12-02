import gc
import os
import sys

import torch

from parameters import get_args
from data_loader import load_dataset, create_train_val_test_split, create_unlearning_data
from train import train_or_load_model
from logger import setup_logging, get_logger
from unlearning.MEU import MEU
from utils import set_seed, b2gb
from main import execute_meu_stages, meu_log


def main():
    sys.argv = [
        'profile_memory.py',
        '--dataset', os.environ.get('PROFILE_DATASET', 'Reddit'),
        '--model', os.environ.get('PROFILE_MODEL', 'GAT'),
        '--unlearning_method', 'MEU',
        '--downstream_task', os.environ.get('PROFILE_DOWNSTREAM_TASK', 'link'),
        '--unlearning_task', os.environ.get('PROFILE_UNLEARNING_TASK', 'edge'),
        '--unlearning_ratio', os.environ.get('PROFILE_UNLEARNING_RATIO', '0.1'),
        '--result_path', 'None',
    ]
    args = get_args()
    setup_logging(args.log_dir)
    logger = get_logger(__name__)
    set_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")
    if device.type == 'cuda':
        logger.info(f"GPU: {torch.cuda.get_device_name(device)}")
        total_memory = torch.cuda.get_device_properties(device).total_memory
        logger.info(f"GPU memory: {b2gb(total_memory):.2f} GB")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    gc.collect()

    os.makedirs(args.cache_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)
    data, num_classes, num_features = load_dataset(args.dataset, 'data', seed=args.seed)
    data = create_train_val_test_split(
        data, args, test_size=args.test_size, val_size=args.val_size,
        seed=args.seed, use_cache=True,
    )
    trained_model = train_or_load_model(args, data, num_classes, num_features)
    unlearned_data, unlearn_nodes, unlearn_edges, _ = create_unlearning_data(
        data, args.unlearning_task, args.unlearning_ratio, seed=args.seed
    )

    logger.info(f"MEU Memory Profiling: {args.model}/{args.dataset}")
    unlearning_method = MEU(args, device)
    _, unlearn_time, tracker, meu_model = execute_meu_stages(
        args, unlearning_method, data, unlearned_data, trained_model,
        unlearn_nodes, unlearn_edges, device, logger,
    )
    meu_log(trained_model, meu_model, logger)
    logger.info(f"Total unlearning time: {unlearn_time:.4f}s")
    logger.info(tracker.format_output())
    logger.info(tracker.format_latex_table())

    stage_csv_path = os.path.join(
        args.results_dir,
        f"memory_load_stages_MEU_{args.model}_{args.dataset}.csv",
    )
    tracker.save_to_csv(stage_csv_path)
    logger.info(f"Stage data saved to: {stage_csv_path}")

    if device.type == 'cuda':
        logger.info(f"Peak allocated memory: {b2gb(torch.cuda.max_memory_allocated(device)):.4f} GB")
        logger.info(f"Reserved memory: {b2gb(torch.cuda.memory_reserved(device)):.4f} GB")


if __name__ == '__main__':
    main()
