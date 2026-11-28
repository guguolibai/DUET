<div align="center">

# DUET

### Dual-view Uncertainty Driven Entrusted Teaching for Contrastive Deep Graph Clustering

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4.0-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyG-2.6.1-3C2179?logo=pyg&logoColor=white)](https://pyg.org/)
[![CUDA](https://img.shields.io/badge/CUDA-11.8-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
![Venue](https://img.shields.io/badge/ACM%20MM-2026-1F4E79)

</div>

## Overview

DUET is a contrastive graph clustering framework that addresses the semantic discrepancy between the attribute and structure views of an attributed graph. It encodes Laplacian-filtered node attributes and adjacency rows with two view-specific encoders, and aligns the two views at the embedding and cluster levels through dual-level contrastive learning. For hard samples with inconsistent cross-view predictions, DUET uses the Gamma criterion to identify trustworthy samples, and an entrusted teaching mechanism uses the confident predictions of one view to supervise the other. A symmetric cross-attention module then fuses the calibrated representations into discriminative embeddings for clustering.

The method is evaluated on the CITE, AMAP, BAT, EAT, and UAT benchmark datasets, covering citation networks, co-purchase graphs, and air traffic networks.

## Repository Structure

```
DUET/
├── train.py         # Training and evaluation entry
├── model.py         # DUET architecture (dual-view encoders, cross-attention fusion, classification heads)
├── utils.py         # Data loading, Laplacian filtering, Gamma criterion, losses, and metrics
├── kmeans_gpu.py    # GPU K-means for clustering evaluation
├── opt.py           # Command-line arguments
└── setup.py         # Argument setup
```

## Installation

Python 3.11 is recommended. The experiments were run with CUDA 11.8 on an NVIDIA RTX 4090 GPU. Install the core packages used in this project as follows:

```bash
conda create -n duet python=3.11 -y
conda activate duet

pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu118
pip install torch-geometric==2.6.1

pip install numpy==2.0.1 scipy==1.15.2 scikit-learn==1.6.1
pip install munkres==1.1.4 tqdm==4.67.1
```

For other CUDA versions, install PyTorch using a version compatible with the local CUDA toolkit.

## Data Preparation

Download the benchmark datasets from [Awesome-Deep-Graph-Clustering](https://github.com/yueliu1999/Awesome-Deep-Graph-Clustering) and place them as follows:

```
dataset/<dataset_name>/<dataset_name>_feat.npy    # node attributes  [N, D]
dataset/<dataset_name>/<dataset_name>_adj.npy     # adjacency matrix [N, N]
dataset/<dataset_name>/<dataset_name>_label.npy   # ground-truth labels [N]
```

Supported dataset names are `cite`, `amap`, `bat`, `eat`, and `uat`. For custom data, provide the three files above in the same format. The labels determine the number of clusters and are used to compute ACC, NMI, ARI, and F1.

## Usage

Set the target datasets in `train.py`:

```python
for dataset in ["cite"]:
    train(dataset)
```

Run the experiment:

```bash
python train.py
```

The scripts use `cuda:0` by default. Modify `args.device` in `train.py` and the `device` argument of `phi` in `utils.py` to use another device.

## Output

Each dataset is trained with 10 random seeds by default (`--runs`). Results are appended to `result.csv`, including the ACC, NMI, ARI, and F1 of each run, followed by the mean and standard deviation of each metric.

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{wang2026duet,
  title={DUET: Dual-view Uncertainty Driven Entrusted Teaching for Contrastive Deep Graph Clustering},
  author={Wang, Yaoyuzhi and Yi, Siyu and Wang, Yifan and Qiao, Ziyue and Liu, Xianggen and Ju, Wei},
  booktitle={Proceedings of the 34th ACM International Conference on Multimedia},
  year={2026},
  doi={10.1145/3767308.3836407}
}
```
