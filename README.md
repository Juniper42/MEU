# Lightweight Graph Unlearning via Attribution-Energy Subspace Projection

## Abstract

Graph unlearning aims to remove the influence of specific nodes or edges from a trained graph neural network (GNN) without retraining it from scratch. As training data may become outdated, inaccurate, or privacy-sensitive, graph unlearning has attracted increasing attention. However, many existing methods update trained model weights shared across all nodes or insert learnable networks to revise graph embeddings, which can lead to substantial memory consumption on large-scale graphs. To address this issue, we propose \textbf{Light}weight \textbf{G}raph \textbf{U}nlearning (\textbf{LightGU}), a memory-efficient framework that confines the unlearning to a compact subspace within each GNN layer, thereby lowering the memory cost of unlearning. Our key insight is that the removed data affects each layer primarily along a few dominant directions, and that this influence is unevenly distributed across layers. Accordingly, we leverage the removed data's \emph{attribution energy} as a computationally inexpensive signal that helps locate these directions and size the per-layer correction. Guided by this signal, we design the \textbf{Attribution-Energy Subspace Eraser} (AESE), a parameter-efficient module attached to each layer that derives a per-layer influence subspace from the removed data, adaptively sizes this subspace and modulates the update magnitude according to the layerwise attribution energy, and confines the correction within it. While keeping the trained GNN frozen, LightGU updates the erasers along directions orthogonal to the retained-data subspace, steering the correction toward the unlearning objective while causing minimal interference with the representations of retained data. On five datasets of varying scale (up to 114 million edges), LightGU achieves the lowest cumulative memory load in most settings and reduces peak GPU memory by more than 70\% in the profiled large-scale setting, while achieving MI-AUC values close to retraining.

## Setup and Installation

1. **Create a conda environment**:
    ```bash
    conda create -n raru python=3.10
    conda activate raru
    ```
2. **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## Quick Start

Run the proposed method (LightGU) with GCN on DBLP:

```bash
python main.py --dataset DBLP --model GCN --unlearning_method LightGU --downstream_task link --unlearning_task edge --unlearning_ratio 0.1
```