# FuzzyGNN-Clust

**Uncertainty-Aware Graph Neural Clustering for Discovery of Ambiguous Morphological Phenotypes in Leukemia Cytology**

> Aadil Rashid Bhat — Department of Computer Sciences, University of Kashmir  
> ORCID: [0000-0003-0474-2370](https://orcid.org/0000-0003-0474-2370)  
> Manuscript submitted to *Current Bioinformatics* (Bentham Science)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AadilRashid/FuzzyGNN-Clust/blob/main/FuzzyGNN_Clust_Experiment.ipynb)

---

## Overview

FuzzyGNN-Clust is a four-stage unsupervised pipeline for soft, uncertainty-aware clustering of medical cell images:

```
Input Images
    │
    ▼
[Stage 1]  Backbone (ResNet50 / Virchow2 / DINOv2) + MC Dropout (T=20)
           → 512-D features + epistemic uncertainty
    │
    ▼
[Stage 2]  Symmetric kNN graph (k=10, cosine similarity)
    │
    ▼
[Stage 3]  2-layer Graph Attention Network (8 heads, ELU)
           → 128-D topology-aware embeddings
    │
    ▼
[Stage 4]  Fuzzy C-Means (m=2)
           → membership matrix U  +  unified uncertainty Ω
```

---

## Key Results

### C-NMC Dataset — Backbone Comparison

The framework is backbone-agnostic. Results improve directly with stronger representations:

| Backbone | Training Data | Silhouette ↑ | DBI ↓ | CHS ↑ | Silhouette (unflagged) ↑ |
|----------|--------------|-------------|-------|-------|--------------------------|
| ResNet50 | ImageNet | 0.4104 | 0.9683 | 2772.1 | 0.4662 |
| **Virchow2** | **3.1M pathology WSIs** | **0.6576** | **1.3358** | **4482.7** | **0.7540** |

Virchow2 improves Silhouette by **+60%** and CHS by **+62%** over ResNet50, confirming that domain-specific pathology foundation models further strengthen the framework.

### Unified Uncertainty Score

| Metric | ResNet50 | Virchow2 |
|--------|----------|----------|
| Mean Ω | 0.4147 ± 0.1709 | 0.3733 ± 0.2079 |
| Flag rate | 10.0% | 10.0% |

---

## Repository Structure

```
FuzzyGNN-Clust/
├── FuzzyGNN_Clust_Experiment.ipynb   # Full Colab experiment notebook
├── build_notebook.py                  # Script to regenerate the notebook
├── experiment.py                      # Standalone pipeline (CLI)
├── models.py                          # FeatureExtractor + GATEncoder
├── utils.py                           # FCM, uncertainty, metrics, dataset loaders
├── requirements.txt
└── README.md
```

---

## Quick Start

### Run in Google Colab (recommended)

Click the badge above or open:  
**https://colab.research.google.com/github/AadilRashid/FuzzyGNN-Clust/blob/main/FuzzyGNN_Clust_Experiment.ipynb**

Set Runtime → T4 GPU, then run all cells. Synthetic data runs in ~3 min with no setup.

### Local installation

```bash
git clone https://github.com/AadilRashid/FuzzyGNN-Clust.git
cd FuzzyGNN-Clust
pip install -r requirements.txt
```

### Run experiment (CLI)

```bash
# Synthetic data (no datasets needed)
python experiment.py

# C-NMC dataset
python experiment.py --data_dir /path/to/C-NMC --dataset_name C-NMC

# AML-LMU dataset
python experiment.py --data_dir /path/to/AML-LMU --dataset_name AML-LMU
```

---

## Notebook Configuration

In Cell 4 of the Colab notebook:

| Option | Values | Notes |
|--------|--------|-------|
| `DATASET` | `'synthetic'`, `'cnmc'`, `'aml'` | `synthetic` needs no data |
| `BACKBONE` | `'resnet50'`, `'virchow2'`, `'dinov2'` | Virchow2 needs HF access |
| `SEEDS` | `[42]` or `[42,123,256,512,1024]` | Multi-seed for mean±std |
| `USE_KAGGLE` | `True` / `False` | Auto-download C-NMC from Kaggle |

### Downloading C-NMC

Set `USE_KAGGLE = True` and add your Kaggle API token in Cell 5.  
Dataset slug: `andrewmvd/leukemia-classification`

### Using Virchow2

1. Create a free account at https://huggingface.co
2. Request access at https://huggingface.co/paige-ai/Virchow2 (usually instant)
3. Set `BACKBONE = 'virchow2'` and add your HF token in Cell 6

---

## Supported Backbones

| Backbone | Source | Dim | Access |
|----------|--------|-----|--------|
| ResNet50 | ImageNet (torchvision) | 2048→512 | Open |
| DINOv2-large | Meta AI | 1024→512 | Open |
| Virchow2 | Paige AI (3.1M pathology WSIs) | 1280→512 | Free HF registration |

---

## Outputs

Every run saves to `OUT_DIR`:

| File | Description |
|------|-------------|
| `embeddings.npy` | (N, 128) GAT embeddings |
| `memberships.npy` | (N, c) fuzzy membership matrix U |
| `hard_labels.npy` | (N,) hard cluster assignments |
| `omega.npy` | (N,) unified uncertainty scores Ω |
| `results.json` | All metrics: SS, DBI, CHS, ARI, NMI |
| `aggregated_results.json` | mean±std across all seeds |
| `experiment_report.txt` | Human-readable summary |
| `tsne.png` / `umap.png` | Feature evolution visualisations |
| `permutation_test.json` | Statistical significance (p-value) |
| `{tag}_results.zip` | Everything in one file |

---

## Methods

### Stage 1 — Feature Extraction with MC Dropout

Backbone (frozen) extracts features, projected to 512-D with L2 normalisation.  
Dropout (p=0.3) kept active at inference for T=20 stochastic passes.  
Mean feature used for graph; variance across passes gives epistemic uncertainty u_epi.

### Stage 2 — Feature-Similarity Graph

Symmetric kNN graph (k=10, cosine similarity). Encodes feature manifold structure.

### Stage 3 — Graph Attention Network

Two-layer GAT trained with self-supervised graph reconstruction:
```
L = mean_over_edges[ (A_ij - σ(z_i · z_j))² ] + λ‖W‖²_F
```
Layer 1: 8 heads × 64 dims → 512 (concat, ELU, BatchNorm)  
Layer 2: 1 head → 128 (ELU, BatchNorm)

### Stage 4 — Fuzzy C-Means + Unified Uncertainty

FCM (m=2) on 128-D GAT embeddings. Unified uncertainty:
```
Ω_i = β · norm(u_epi_i) + (1−β) · norm(H_fuzz_i)
```
Samples with Ω_i > τ (90th percentile) flagged for expert review.

---

## Citation

```bibtex
@article{bhat2025fuzzygnn,
  title   = {FuzzyGNN-Clust: Uncertainty-Aware Graph Neural Clustering for
             Discovery of Ambiguous Morphological Phenotypes in Leukemia Cytology},
  author  = {Bhat, Aadil Rashid},
  journal = {Current Bioinformatics},
  year    = {2025},
  note    = {Under review}
}
```

---

## Datasets

- **C-NMC**: Gupta A, Gupta R. ALL Challenge dataset of ISBI 2019. *Cancer Imaging Archive*, 2019. https://doi.org/10.7937/tcia.2019.dc64i46r  
  Kaggle: `andrewmvd/leukemia-classification`
- **AML-LMU**: Matek C, et al. Human-level recognition of blast cells in AML. *Nature Machine Intelligence*, 2019. https://doi.org/10.1038/s42256-019-0101-9

---

## License

MIT License — see [LICENSE](LICENSE) for details.
