# Memory-Efficient Unlearning of Graph Neural Networks via Energy Subspace Projection

## Abstract

Existing graph unlearning methods have explored various strategies, including submodel updates, second-order influence estimation, and auxiliary modules, to remove the influence of specified data from trained graph neural networks (GNNs). However, these methods incur substantial memory overhead because they typically process full multi-hop neighborhoods and correct each GNN layer in its full parameter or representation space. To address this limitation, we propose **Memory-Efficient Unlearning of Graph Neural Networks (MEU)** via Energy Subspace Projection, which reduces memory overhead by performing unlearning in low-dimensional, layer-specific subspaces on a sampled affected subgraph. Specifically, based on the layer-wise gradient discrepancy caused by the forgotten data, we define attribution energy to measure how strongly each layer is affected. MEU then introduces an **Attribution-Energy Subspace Eraser (AESE)** at each GNN layer, which confines the unlearning to the subspace spanned by the dominant gradient directions of that layer. The subspace dimension and unlearning magnitude of each AESE are adapted to the attribution energy of each GNN layer, so that layers less affected by the forgotten data receive smaller subspaces and thus use less memory. To preserve the utility of the unlearned model, MEU projects the coefficient updates onto the orthogonal complement of the dominant retained-data gradient directions. After optimization, each AESE is merged into the original weights of the trained GNN. Experiments spanning four GNN backbones (`GCN`, `SGC`, `GAT`, `GIN`) and five datasets (`DBLP`, `Physics`, `WordNet18RR`, `Yelp`, `Reddit`, up to 114.6 million edges) show that, on average, MEU reduces cumulative GPU memory consumption and improves both model utility and unlearning effectiveness relative to the baselines.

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

## Supported Methods, Backbones, and Datasets

- **Methods**: `MEU`, `Retrain` (gold standard), and 7 baselines spanning five families: `GraphEraser`, `GIF`, `IDEA`, `ETR`, `TCGU`, `GNNDelete`, `MEGU`.
- **Backbones**: `GCN`, `SGC`, `GAT`, `GIN` (default depth `L = 5`, `hidden_dim = 256`, `num_heads = 4` for GAT).
- **Datasets**: `DBLP`, `Physics`, `WordNet18RR`, `Yelp`, `Reddit` (full graphs by default; use `--subgraph_ratio < 1.0` only for lightweight debugging).
- **Metrics**: `Macro-F1`, `MI-AUC = max(AUC, 1 - AUC)`, `Time (s)`, peak GPU `Memory (GB)`, cumulative memory `Load (GB·s)`, and stage-wise `Method Load (GB·s)`.