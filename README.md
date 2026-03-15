# FuzzyGNN-Clust

**Fuzzy-Enhanced Graph Neural Network Framework for Uncertainty-Aware Medical Image Clustering**

> Aadil Rashid Bhat — Department of Computer Sciences, University of Kashmir  
> ORCID: [0000-0003-0474-2370](https://orcid.org/0000-0003-0474-2370)  
> Manuscript submitted to *International Journal of Computers and Applications* (Taylor & Francis)

---

## Overview

FuzzyGNN-Clust is a four-stage unsupervised pipeline for soft, uncertainty-aware clustering of medical cell images:

```
Input Images
    │
    ▼
[Stage 1]  ResNet50 (frozen) + MC Dropout (T=20)  →  512-D features + epistemic uncertainty
    │
    ▼
[Stage 2]  Symmetric kNN graph (k=10, cosine similarity)
    │
    ▼
[Stage 3]  2-layer Graph Attention Network (8 heads, ELU)  →  128-D embeddings
    │
    ▼
[Stage 4]  Fuzzy C-Means (m=2)  →  membership matrix U  +  unified uncertainty Ω
```

Key results on public leukemia datasets:

| Dataset | Silhouette ↑ | DBI ↓ | vs K-means |
|---------|-------------|-------|------------|
| C-NMC (4,944 images) | **0.168** | **2.41** | 5.25× |
| AML-LMU (17,447 images) | **0.214** | **1.89** | 2.23× |

---

## Repository Structure

```
FuzzyGNN-Clust/
├── experiment.py      # Main pipeline — run this
├── models.py          # FeatureExtractor (ResNet50 + MC Dropout) and GATEncoder
├── utils.py           # Dataset loading, Fuzzy C-Means, uncertainty, metrics
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/AadilRashid/FuzzyGNN-Clust.git
cd FuzzyGNN-Clust
pip install -r requirements.txt
```

Tested with Python 3.10+, PyTorch 1.12+, CUDA 11.6 (also runs on CPU).

---

## Quick Start

### Synthetic data (no datasets needed)

```bash
python experiment.py
```

Runs the full pipeline on 600 synthetic images. Useful for verifying the installation and understanding the output format.

### C-NMC dataset

Download from the [TCIA C-NMC Challenge](https://doi.org/10.7937/tcia.2019.dc64i46r) and point `--data_dir` at the root folder containing the images:

```bash
python experiment.py \
    --data_dir /path/to/C-NMC \
    --dataset_name C-NMC \
    --out_dir results/cnmc
```

### AML-Cytomorphology_LMU dataset

Download from [The Cancer Imaging Archive](https://doi.org/10.1038/s42256-019-0101-9):

```bash
python experiment.py \
    --data_dir /path/to/AML-LMU \
    --dataset_name AML-LMU \
    --out_dir results/aml
```

---

## All Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--data_dir` | `None` | Root image directory. Omit for synthetic run. |
| `--dataset_name` | `synthetic` | Tag for output files. |
| `--out_dir` | `results` | Output directory. |
| `--feat_dim` | `512` | ResNet50 projection dimension. |
| `--gat_out_dim` | `128` | GAT final embedding dimension. |
| `--k` | `10` | kNN graph neighbourhood size. |
| `--mc_passes` | `20` | Monte Carlo dropout passes (T). |
| `--dropout` | `0.3` | Dropout rate (feature extractor + GAT). |
| `--gat_epochs` | `200` | Maximum GAT training epochs. |
| `--gat_lr` | `1e-3` | Adam learning rate for GAT. |
| `--gat_wd` | `1e-4` | Weight decay (λ regularisation). |
| `--patience` | `20` | Early stopping patience. |
| `--fcm_m` | `2.0` | FCM fuzziness parameter m. |
| `--fcm_n_init` | `10` | FCM random restarts (best J_m kept). |
| `--beta` | `0.5` | Uncertainty blend: 0 = FCM entropy only, 1 = MC only. |
| `--flag_pct` | `90.0` | Percentile threshold τ for ambiguous flagging. |
| `--batch_size` | `64` | DataLoader batch size. |
| `--n_synthetic` | `600` | Synthetic dataset size when no data_dir given. |
| `--seed` | `42` | Global random seed. |
| `--device` | `auto` | `auto`, `cuda`, or `cpu`. |

---

## Outputs

All outputs are saved to `--out_dir`:

| File | Description |
|------|-------------|
| `{name}_results.json` | All metrics: silhouette, DBI, CHS, per-cluster stats, flag rate |
| `{name}_embeddings.npy` | (N, 128) GAT embeddings |
| `{name}_memberships.npy` | (N, c) fuzzy membership matrix U |
| `{name}_hard_labels.npy` | (N,) hard cluster assignments (argmax of U) |
| `{name}_omega.npy` | (N,) unified uncertainty scores Ω |
| `{name}_gat_loss.npy` | GAT training loss history |

---

## Methods

### Stage 1 — Feature Extraction with MC Dropout

ResNet50 pretrained on ImageNet extracts 2048-D GAP features, projected to 512-D with L2 normalisation. Dropout (p=0.3) is kept active at inference for T=20 stochastic passes. The mean feature is used for graph construction; variance across passes gives epistemic uncertainty u_epi.

### Stage 2 — Feature-Similarity Graph

Symmetric kNN graph with cosine similarity edge weights. Each node is connected to its k=10 nearest neighbours (or vice versa). This encodes the feature manifold structure so the GAT can propagate information between morphologically similar cells.

### Stage 3 — Graph Attention Network

Two-layer GAT trained with a self-supervised graph reconstruction objective:

```
L = mean_over_edges[ (A_ij - σ(z_i · z_j))² ] + λ‖W‖²_F
```

Layer 1: 8 attention heads × 64 dims → 512 (concat, ELU, BatchNorm)  
Layer 2: 1 head → 128 (ELU, BatchNorm)

### Stage 4 — Fuzzy C-Means + Unified Uncertainty

FCM (m=2, k-means++ init, 10 restarts) on 128-D GAT embeddings. Unified uncertainty:

```
Ω_i = β · norm(u_epi_i) + (1−β) · norm(H_fuzz_i)
```

where H_fuzz is Shannon entropy of membership row i. Samples with Ω_i > τ (90th percentile) are flagged for expert review.

---

## Citation

If you use this code, please cite:

```bibtex
@article{bhat2025fuzzygnn,
  title   = {FuzzyGNN-Clust: A Fuzzy-Enhanced Graph Neural Network Framework
             for Uncertainty-Aware Medical Image Clustering},
  author  = {Bhat, Aadil Rashid},
  journal = {International Journal of Computers and Applications},
  year    = {2025},
  note    = {Under review}
}
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Datasets

- **C-NMC**: Gupta A, Gupta R. ALL Challenge dataset of ISBI 2019. *Cancer Imaging Archive*, 2019. https://doi.org/10.7937/tcia.2019.dc64i46r
- **AML-LMU**: Matek C, et al. Human-level recognition of blast cells in acute myeloid leukaemia with convolutional neural networks. *Nature Machine Intelligence*, 2019. https://doi.org/10.1038/s42256-019-0101-9
