import argparse


def get_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='Graph Neural Network Unlearning')
    
    # 基础参数
    parser.add_argument('--device', type=str, default='cuda', 
                       help='设备类型 (cuda/cpu)')
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子')
    parser.add_argument('--dataset', type=str, default='Cora',
                       choices=['Cora', 'CiteSeer', 'PubMed', 'CS', 'Physics', 'Reddit', 'Reddit2', 'WordNet18RR', 'DBLP', 'Yelp'],
                       help='数据集名称')
    parser.add_argument('--model', type=str, default='GCN',
                       choices=['GCN', 'SGC', 'GAT', 'GIN'],
                       help='模型类型')

    
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=500,
                       help='训练轮数')
    parser.add_argument('--lr', type=float, default=0.01,
                       help='学习率')
    parser.add_argument('--weight_decay', type=float, default=5e-5,
                       help='权重衰减')
    parser.add_argument('--patience', type=int, default=20,
                       help='早停耐心值')
    parser.add_argument('--num_layers', type=int, default=5,
                       help='模型层数')
    parser.add_argument('--hidden_dim', type=int, default=256,
                       help='隐藏层维度')
    parser.add_argument('--dropout', type=float, default=0.3,
                       help='Dropout率')
    parser.add_argument('--batch_size', type=int, default=512,
                       help='批次大小')
    parser.add_argument('--use_batch_training', action='store_true',
                       help='是否启用批处理训练')
    parser.add_argument('--num_neighbors', type=int, nargs='+', default=[10, 10],
                       help='每层邻居采样大小列表 (默认 [10, 10])')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='数据加载器的工作进程数')

    # GAT特定参数
    parser.add_argument('--num_heads', type=int, default=4,
                       help='GAT注意力头数')
    
    # 遗忘参数
    parser.add_argument('--unlearning_method', type=str, default='Retrain',
                       choices=['Retrain', 'GNNDelete', 'GIF', 'GraphEraser', 'IDEA', 'LightGU', 'ETR', 'MEGU'],
                       help='遗忘方法')
    parser.add_argument('--unlearning_ratio', type=float, default=0.05,
                       help='遗忘比例 (默认5%)')
    parser.add_argument('--unlearning_task', type=str, default='node',
                       choices=['node', 'edge'],
                       help='遗忘类型')
    
    # 下游任务参数
    parser.add_argument('--downstream_task', type=str, default='link',
                       choices=['link', 'node'],
                       help='下游任务类型')
    
    # 数据划分参数
    parser.add_argument('--test_size', type=float, default=0.2,
                       help='测试集比例 (默认0.2)')
    parser.add_argument('--val_size', type=float, default=0.0,
                       help='验证集比例 (默认0.0，为0时使用测试集作为验证集)')
    
    # 其他参数
    parser.add_argument('--cache_dir', type=str, default='.cache',
                       help='模型缓存目录')
    parser.add_argument('--results_dir', type=str, default='results',
                       help='结果保存目录')
    parser.add_argument('--log_dir', type=str, default='logs',
                       help='日志保存目录')
    parser.add_argument('--result_path', type=str, default=None,
                       help='CSV结果文件路径，默认自动生成路径，指定为None则不保存CSV文件')
    
    # GNNDelete特定参数
    parser.add_argument('--gnndelete_epochs', type=int, default=100,
                       help='GNNDelete训练轮数')
    parser.add_argument('--gnndelete_lr', type=float, default=0.001,
                       help='GNNDelete学习率')
    parser.add_argument('--gnndelete_alpha', type=float, default=0.5,
                       help='GNNDelete随机性损失权重')
    parser.add_argument('--gnndelete_loss_type', type=str, default='mse',
                       choices=['mse', 'cosine', 'kld'],
                       help='GNNDelete损失类型')
    
    # GIF特定参数
    parser.add_argument('--gif_iteration', type=int, default=10,
                       help='GIF牛顿法迭代次数')
    parser.add_argument('--gif_damp', type=float, default=0.001,
                       help='GIF阻尼参数')
    parser.add_argument('--gif_scale', type=float, default=1000,
                       help='GIF缩放参数')
    
    # GraphEraser特定参数
    parser.add_argument('--eraser_num_shards', type=int, default=5,
                       help='GraphEraser分片数量')
    parser.add_argument('--eraser_aggregation', type=str, default='mean',
                       choices=['mean', 'max', 'min'],
                       help='GraphEraser聚合方法')
    
    # IDEA特定参数
    parser.add_argument('--idea_iteration', type=int, default=20,
                       help='IDEA共轭梯度迭代次数')
    parser.add_argument('--idea_damp', type=float, default=0.01,
                       help='IDEA阻尼参数')
    parser.add_argument('--idea_scale', type=float, default=1000,
                       help='IDEA缩放参数')
    parser.add_argument('--idea_gaussian_std', type=float, default=0.01,
                       help='IDEA高斯噪声标准差')
    parser.add_argument('--idea_gaussian_mean', type=float, default=0.0,
                       help='IDEA高斯噪声均值')
    parser.add_argument('--idea_l', type=float, default=1.0,
                       help='IDEA利普希茨常数')
    parser.add_argument('--idea_lambda', type=float, default=0.01,
                       help='IDEA强凸性参数')
    parser.add_argument('--idea_c', type=float, default=1.0,
                       help='IDEA损失边界参数')
    
    # LightGU特定参数
    parser.add_argument('--lightgu_epochs', type=int, default=30,
                       help='LightGU训练轮数')
    parser.add_argument('--lightgu_lr', type=float, default=0.001,
                       help='LightGU学习率')
    parser.add_argument('--lightgu_k_hop', type=int, default=2,
                       help='LightGU影响区域的k跳数')
    parser.add_argument('--lightgu_r_min', type=int, default=2,
                       help='LightGU最小秩')
    parser.add_argument('--lightgu_r_max', type=int, default=8,
                       help='LightGU最大秩')
    parser.add_argument('--lightgu_tau_low', type=float, default=0.1,
                       help='LightGU低影响阈值')
    parser.add_argument('--lightgu_tau_high', type=float, default=0.5,
                       help='LightGU高影响阈值')
    parser.add_argument('--lightgu_lambda_f', type=float, default=2.0,
                       help='LightGU遗忘损失权重')
    parser.add_argument('--lightgu_lambda_r', type=float, default=1.0,
                       help='LightGU保留损失权重')
    parser.add_argument('--lightgu_lambda_b', type=float, default=0.05,
                       help='LightGU边界损失权重')
    parser.add_argument('--lightgu_lambda_reg', type=float, default=0.01,
                       help='LightGU正则化损失权重')
    parser.add_argument('--lightgu_alpha_scale', type=float, default=1.0,
                       help='LightGU LoRA缩放因子')

    # ETR特定参数（Erase then Rectify）
    parser.add_argument('--etr_erase_ratio', type=float, default=0.01,
                       help='ETR Erase阶段修改参数的比例 m（top-m% 阈值），与论文中 m 一致')
    parser.add_argument('--etr_lambda', type=float, default=0.3,
                       help='ETR Rectify阶段一步梯度下降的学习率 λ')
    parser.add_argument('--etr_hops', type=int, default=2,
                       help='ETR计算受影响节点邻域时使用的跳数')
    parser.add_argument('--etr_label_smoothing', type=float, default=0.0,
                       help='ETR计算参数重要性时使用的 CrossEntropy 标签平滑系数')

    # MEGU特定参数
    parser.add_argument('--megu_unlearn_lr', type=float, default=0.05,
                       help='MEGU unlearning 学习率（同时作用于 base model 与 GATE 操作子）')
    parser.add_argument('--megu_kappa', type=float, default=0.01,
                       help='MEGU 遗忘项权重 κ')
    parser.add_argument('--megu_alpha1', type=float, default=0.8,
                       help='MEGU CorrectAndSmooth correction_alpha')
    parser.add_argument('--megu_alpha2', type=float, default=0.5,
                       help='MEGU CorrectAndSmooth smoothing_alpha')
    parser.add_argument('--megu_epochs', type=int, default=30,
                       help='MEGU 联合优化轮数')
    parser.add_argument('--megu_num_correction_layers', type=int, default=80,
                       help='MEGU CorrectAndSmooth correction 层数')
    parser.add_argument('--megu_num_smoothing_layers', type=int, default=80,
                       help='MEGU CorrectAndSmooth smoothing 层数')
    parser.add_argument('--megu_num_layers', type=int, default=2,
                       help='MEGU HIN 选择时的特征传播层数')
    parser.add_argument('--megu_kd_temperature', type=float, default=1.5,
                       help='MEGU 知识蒸馏温度 T')

    return parser.parse_args()
