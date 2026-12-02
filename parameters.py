import argparse


def get_args():
    parser = argparse.ArgumentParser(description='Graph Neural Network Unlearning')

    parser.add_argument('--device', type=str, default='cuda', help='Device type (cuda/cpu)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument(
        '--dataset', type=str, default='Cora',
        choices=['Cora', 'CiteSeer', 'PubMed', 'CS', 'Physics', 'Reddit', 'Reddit2', 'WordNet18RR', 'DBLP', 'Yelp'],
        help='Dataset name',
    )
    parser.add_argument(
        '--model', type=str, default='GCN', choices=['GCN', 'SGC', 'GAT', 'GIN'],
        help='GNN backbone',
    )

    parser.add_argument('--epochs', type=int, default=500, help='Initial training epochs')
    parser.add_argument('--lr', type=float, default=0.01, help='Initial training learning rate')
    parser.add_argument('--weight_decay', type=float, default=5e-5, help='Weight decay')
    parser.add_argument('--patience', type=int, default=20, help='Early-stopping patience')
    parser.add_argument('--num_layers', type=int, default=5, help='Number of message-passing layers')
    parser.add_argument('--hidden_dim', type=int, default=256, help='Hidden dimension')
    parser.add_argument('--dropout', type=float, default=0.3, help='Dropout rate')
    parser.add_argument('--batch_size', type=int, default=512, help='Training batch size')
    parser.add_argument('--use_batch_training', action='store_true', help='Enable neighbor-batch training')
    parser.add_argument(
        '--num_neighbors', type=int, nargs='+', default=[10, 10],
        help='Neighbor sample sizes for initial training',
    )
    parser.add_argument('--num_workers', type=int, default=4, help='Data loader workers')
    parser.add_argument('--num_heads', type=int, default=4, help='GAT attention heads')

    parser.add_argument(
        '--unlearning_method', type=str, default='Retrain',
        choices=['Retrain', 'GNNDelete', 'GIF', 'GraphEraser', 'IDEA', 'MEU', 'ETR', 'MEGU'],
        help='Unlearning method',
    )
    parser.add_argument('--unlearning_ratio', type=float, default=0.1, help='Unlearning ratio')
    parser.add_argument(
        '--unlearning_task', type=str, default='edge', choices=['node', 'edge'],
        help='Unlearning scenario',
    )
    parser.add_argument(
        '--downstream_task', type=str, default='link', choices=['link', 'node'],
        help='Downstream task',
    )
    parser.add_argument('--test_size', type=float, default=0.2, help='Test split ratio')
    parser.add_argument(
        '--val_size', type=float, default=0.0,
        help='Validation split ratio; zero uses the test split for validation',
    )

    parser.add_argument('--cache_dir', type=str, default='.cache', help='Model cache directory')
    parser.add_argument('--results_dir', type=str, default='results', help='Results directory')
    parser.add_argument('--log_dir', type=str, default='logs', help='Log directory')
    parser.add_argument(
        '--result_path', type=str, default=None,
        help='Result CSV path; use None to disable CSV output',
    )

    parser.add_argument('--gnndelete_epochs', type=int, default=100, help='GNNDelete training epochs')
    parser.add_argument('--gnndelete_lr', type=float, default=0.001, help='GNNDelete learning rate')
    parser.add_argument('--gnndelete_alpha', type=float, default=0.5, help='GNNDelete randomness loss weight')
    parser.add_argument(
        '--gnndelete_loss_type', type=str, default='mse', choices=['mse', 'cosine', 'kld'],
        help='GNNDelete loss type',
    )

    parser.add_argument('--gif_iteration', type=int, default=10, help='GIF Newton iterations')
    parser.add_argument('--gif_damp', type=float, default=0.001, help='GIF damping')
    parser.add_argument('--gif_scale', type=float, default=1000, help='GIF scaling factor')

    parser.add_argument('--eraser_num_shards', type=int, default=5, help='GraphEraser shard count')
    parser.add_argument(
        '--eraser_aggregation', type=str, default='mean', choices=['mean', 'max', 'min'],
        help='GraphEraser aggregation method',
    )

    parser.add_argument('--idea_iteration', type=int, default=20, help='IDEA conjugate-gradient iterations')
    parser.add_argument('--idea_damp', type=float, default=0.01, help='IDEA damping')
    parser.add_argument('--idea_scale', type=float, default=1000, help='IDEA scaling factor')
    parser.add_argument('--idea_gaussian_std', type=float, default=0.01, help='IDEA Gaussian noise standard deviation')
    parser.add_argument('--idea_gaussian_mean', type=float, default=0.0, help='IDEA Gaussian noise mean')
    parser.add_argument('--idea_l', type=float, default=1.0, help='IDEA Lipschitz constant')
    parser.add_argument('--idea_lambda', type=float, default=0.01, help='IDEA strong-convexity constant')
    parser.add_argument('--idea_c', type=float, default=1.0, help='IDEA loss bound')

    parser.add_argument('--meu_epochs', type=int, default=30, help='AESE coefficient optimization steps')
    parser.add_argument('--meu_lr', type=float, default=0.001, help='AESE coefficient step size')
    parser.add_argument(
        '--meu_k_hop', type=int, default=None,
        help='Affected-subgraph hop count; defaults to the model depth',
    )
    parser.add_argument(
        '--meu_neighbor_sample_size', type=int, default=100,
        help='Neighbors sampled per frontier node and hop; -1 uses all neighbors',
    )
    parser.add_argument('--meu_r_min', type=int, default=4, help='Minimum AESE subspace dimension')
    parser.add_argument('--meu_r_max', type=int, default=32, help='Maximum AESE subspace dimension')
    parser.add_argument(
        '--meu_retain_batch_size', type=int, default=32,
        help='Retained samples used for per-sample gradient estimation',
    )

    parser.add_argument('--etr_erase_ratio', type=float, default=0.01, help='ETR parameter modification ratio')
    parser.add_argument('--etr_lambda', type=float, default=0.3, help='ETR rectification learning rate')
    parser.add_argument('--etr_hops', type=int, default=2, help='ETR affected-neighborhood hops')
    parser.add_argument('--etr_label_smoothing', type=float, default=0.0, help='ETR label smoothing')

    parser.add_argument('--megu_unlearn_lr', type=float, default=0.05, help='MEGU unlearning learning rate')
    parser.add_argument('--megu_kappa', type=float, default=0.01, help='MEGU unlearning loss weight')
    parser.add_argument('--megu_alpha1', type=float, default=0.8, help='MEGU correction alpha')
    parser.add_argument('--megu_alpha2', type=float, default=0.5, help='MEGU smoothing alpha')
    parser.add_argument('--megu_epochs', type=int, default=30, help='MEGU joint optimization epochs')
    parser.add_argument('--megu_num_correction_layers', type=int, default=80, help='MEGU correction layers')
    parser.add_argument('--megu_num_smoothing_layers', type=int, default=80, help='MEGU smoothing layers')
    parser.add_argument('--megu_num_layers', type=int, default=2, help='MEGU influence-selection propagation layers')
    parser.add_argument('--megu_kd_temperature', type=float, default=1.5, help='MEGU distillation temperature')

    return parser.parse_args()
