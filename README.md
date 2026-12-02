# Memory-Efficient Unlearning of Graph Neural Networks via Energy Subspace Projection

## Abstract

Existing graph unlearning methods remove the influence of specified data from trained graph neural networks (GNNs) through sub-model updates, second-order influence estimation, or auxiliary modules, incurring substantial memory overhead from gradient storage, optimizer states, Hessian-related computations, and multi-hop neighborhood expansion. Yet they overlook how this influence varies across GNN layers. Comparing gradients of the original GNN and its counterpart retrained without the forgotten data reveals layer-wise heterogeneity in gradient discrepancy. We define each layer's attribution energy as the squared Frobenius norm of its gradient discrepancy and find that it varies substantially across layers. Moreover, in most layers, a few leading singular components capture most of the discrepancy energy. Motivated by these observations, we propose Memory-Efficient Unlearning of Graph Neural Networks (MEU) via Energy Subspace Projection. MEU samples an affected subgraph to limit multi-hop neighborhood expansion and introduces an Attribution-Energy Subspace Eraser (AESE) at each layer. Each AESE confines the correction to a low-dimensional subspace spanned by the dominant gradient directions of the layer and adapts the subspace dimension and correction magnitude to the attribution energy of the layer. MEU freezes the original trained GNN, optimizes only the AESE coefficients, and projects the coefficient updates onto the orthogonal complement of the dominant retained-data gradient directions to reduce interference with retained data. The learned corrections are then merged into the original GNN. Across four GNN backbones and five datasets with up to 114 million edges, MEU achieves the lowest cumulative memory consumption in most settings while maintaining competitive model utility and unlearning effectiveness. It also reduces peak GPU memory on Reddit with GAT by 47.5% relative to ETR, the baseline with the lowest peak memory.

## Setup and Installation

1. Create a conda environment:
    ```bash
    conda create -n meu python=3.10
    conda activate meu
    ```
2. Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Quick Start

Run MEU with GCN on DBLP for edge unlearning and link prediction:

```bash
python main.py --dataset DBLP --model GCN --unlearning_method MEU --downstream_task link --unlearning_task edge --unlearning_ratio 0.1
```

The affected-subgraph hop count defaults to the model depth. The default neighbor sample size is 100, the minimum AESE dimension is 4, and the retained gradients are estimated in batches of 32 samples. Use `--meu_k_hop`, `--meu_neighbor_sample_size`, `--meu_r_min`, `--meu_r_max`, and `--meu_retain_batch_size` to override these settings.
