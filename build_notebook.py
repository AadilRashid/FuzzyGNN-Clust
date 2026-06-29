"""
build_notebook.py
Generates FuzzyGNN_Clust_Experiment.ipynb programmatically.
Run this script locally whenever new cells are added.
"""

import json

NB = {"nbformat": 4, "nbformat_minor": 0,
      "metadata": {
          "colab": {"provenance": [], "gpuType": "T4"},
          "kernelspec": {"display_name": "Python 3", "name": "python3"},
          "language_info": {"name": "python"},
          "accelerator": "GPU"
      },
      "cells": []}

def md(source):
    NB["cells"].append({"cell_type": "markdown", "metadata": {}, "source": source})

def code(source):
    NB["cells"].append({"cell_type": "code", "execution_count": None,
                         "metadata": {}, "outputs": [], "source": source})

# ── Title ─────────────────────────────────────────────────────────────────────
md("""# FuzzyGNN-Clust: Uncertainty-Aware Graph Neural Clustering
## for Discovery of Ambiguous Morphological Phenotypes in Leukemia Cytology

**Author**: Aadil Rashid Bhat, Department of Computer Sciences, University of Kashmir  
**ORCID**: 0000-0003-0474-2370  
**Repository**: https://github.com/AadilRashid/FuzzyGNN-Clust

---

### What this notebook does
1. Installs all dependencies
2. Clones the FuzzyGNN-Clust repository
3. Downloads C-NMC / AML-LMU datasets or falls back to synthetic data
4. Runs the full 4-stage pipeline (ResNet50 or DINOv2 backbone)
5. Reports all metrics and generates all figures
6. Supports multi-seed reproducibility runs

### Runtime
- Set **Runtime > Change runtime type > T4 GPU** before running
- Full C-NMC run: ~15 min on T4
- Synthetic smoke test: ~3 min on CPU""")

# ── Cell 1: Install ────────────────────────────────────────────────────────────
md("## Cell 1 — Install Dependencies")
code("""!pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu118
!pip install -q scikit-learn scipy numpy matplotlib seaborn umap-learn
!pip install -q transformers timm
!pip install -q kagglehub
print('All dependencies installed.')""")

# ── Cell 2: Clone ─────────────────────────────────────────────────────────────
md("## Cell 2 — Clone Repository")
code("""import os

REPO_DIR = '/content/FuzzyGNN-Clust'
if not os.path.exists(REPO_DIR):
    !git clone https://github.com/AadilRashid/FuzzyGNN-Clust {REPO_DIR}
else:
    !cd {REPO_DIR} && git pull

os.chdir(REPO_DIR)
print(f'Working directory: {os.getcwd()}')
!ls -la""")

# ── Cell 3: GPU ───────────────────────────────────────────────────────────────
md("## Cell 3 — Check GPU")
code("""import torch

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device: {device}')
if device == 'cuda':
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
else:
    print('No GPU — running on CPU (slower but functional).')""")

# ── Cell 4: Config ────────────────────────────────────────────────────────────
md("""## Cell 4 — Configuration

**Edit this cell to control the experiment.**

| Option | Values |
|--------|--------|
| `DATASET` | `'synthetic'`, `'cnmc'`, `'aml'` |
| `BACKBONE` | `'resnet50'`, `'virchow2'`, `'dinov2'` |
| `SEEDS` | list of ints for multi-seed runs |
| `USE_KAGGLE` | `True` to auto-download via Kaggle API |""")
code("""# ── EDIT HERE ────────────────────────────────────────────────────────────────
DATASET      = 'synthetic'  # 'synthetic' | 'cnmc' | 'aml'
BACKBONE     = 'resnet50'   # 'resnet50'  | 'virchow2' | 'dinov2'
SEEDS        = [42]         # [42, 123, 256, 512, 1024] for multi-seed
USE_KAGGLE   = False        # True if kaggle.json uploaded
N_SYNTHETIC  = 600
MC_PASSES    = 20
K_NEIGHBOURS = 10
GAT_EPOCHS   = 200
# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR = {'synthetic': None, 'cnmc': '/content/data/cnmc',
            'aml': '/content/data/aml'}[DATASET]
OUT_DIR  = f'/content/results/{DATASET}_{BACKBONE}'
os.makedirs(OUT_DIR, exist_ok=True)

print(f'Dataset    : {DATASET}')
print(f'Backbone   : {BACKBONE}')
print(f'Seeds      : {SEEDS}')
print(f'Out dir    : {OUT_DIR}')
print(f'MC passes  : {MC_PASSES}')
print(f'k (graph)  : {K_NEIGHBOURS}')
print(f'GAT epochs : {GAT_EPOCHS}')""")

# ── Cell 5: Dataset download ──────────────────────────────────────────────────
md("""## Cell 5 — Dataset Download

**Option A** — Synthetic: skip this cell.  
**Option B** — Kaggle: upload `kaggle.json`, set `USE_KAGGLE=True`.  
**Option C** — Manual: upload zip via Files panel.""")
code("""if DATASET == 'synthetic':
    print('Using synthetic data — no download needed.')

elif USE_KAGGLE and DATASET == 'cnmc':
    import kagglehub
    os.environ['KAGGLE_API_TOKEN'] = 'YOUR_KAGGLE_API_TOKEN_HERE'
    dataset_path = kagglehub.dataset_download('andrewmvd/leukemia-classification')
    DATA_DIR = dataset_path
    print(f'C-NMC downloaded to: {DATA_DIR}')
    count = sum(1 for r, _, fs in os.walk(DATA_DIR)
                for f in fs if f.lower().endswith(('.png','.jpg','.bmp','.tif','.tiff')))
    print(f'Found {count} images')

elif USE_KAGGLE and DATASET == 'aml':
    os.makedirs('/root/.kaggle', exist_ok=True)
    !cp /content/kaggle.json /root/.kaggle/kaggle.json
    !chmod 600 /root/.kaggle/kaggle.json
    os.makedirs('/content/data/aml', exist_ok=True)
    !kaggle datasets download -d nikhilsharma77/aml-cytomorphology-lmu -p /content/data/aml --unzip
    print('AML-LMU downloaded.')

else:
    if DATA_DIR and not os.path.isdir(DATA_DIR):
        print(f'WARNING: {DATA_DIR} not found. Upload dataset or set USE_KAGGLE=True.')
    elif DATA_DIR:
        count = sum(1 for r, _, fs in os.walk(DATA_DIR)
                    for f in fs if f.lower().endswith(('.png','.jpg','.bmp','.tif','.tiff')))
        print(f'Found {count} images in {DATA_DIR}')""")

# ── Cell 6: Backbone ──────────────────────────────────────────────────────────
md("""## Cell 6 — Load Backbone Model

Supports three backbones:
- `resnet50` — ImageNet pretrained, the paper's primary backbone
- `virchow2` — Pathology foundation model (3.1M WSIs, 632M params). Requires HuggingFace login.
- `dinov2` — DINOv2-large, open, no approval needed

All backbones are frozen — only the projection head is trainable.""")
code("""import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

FEAT_DIM      = 512
DROPOUT_RATE  = 0.3
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

class FeatureExtractor(nn.Module):
    def __init__(self, backbone='resnet50', out_dim=512, dropout_rate=0.3):
        super().__init__()
        if backbone == 'resnet50':
            base = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            self.backbone = nn.Sequential(*list(base.children())[:-1])
            in_dim = 2048
        elif backbone == 'virchow2':
            from transformers import AutoModel, PretrainedConfig, AutoConfig
            from huggingface_hub import login
            # Uncomment and set your HuggingFace token if needed:
            # login(token='YOUR_HF_TOKEN_HERE')
            config_dict = PretrainedConfig.get_config_dict('paige-ai/Virchow2', trust_remote_code=True)[0]
            config_dict['num_labels'] = 0
            config_dict.pop('id2label', None)
            config_dict.pop('label2id', None)
            if 'model_args' in config_dict and config_dict['model_args']:
                config_dict['model_args'].pop('num_classes', None)
            config = AutoConfig.for_model(**config_dict)
            self.backbone = AutoModel.from_pretrained(
                'paige-ai/Virchow2', config=config, trust_remote_code=True,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                ignore_mismatched_sizes=True
            )
            in_dim = 1280  # ViT-H/14
        elif backbone == 'dinov2':
            from transformers import AutoModel
            self.backbone = AutoModel.from_pretrained('facebook/dinov2-large')
            in_dim = 1024
        else:
            raise ValueError(f'Unknown backbone: {backbone}')
        self.backbone_name = backbone
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.proj    = nn.Linear(in_dim, out_dim, bias=False)
        self.dropout = nn.Dropout(p=dropout_rate)

    def _forward_features(self, x):
        if self.backbone_name == 'resnet50':
            return self.backbone(x.float()).flatten(1)
        elif self.backbone_name == 'virchow2':
            x16 = x.half() if torch.cuda.is_available() else x.float()
            if hasattr(self.backbone, 'timm_model'):
                feats = self.backbone.timm_model.forward_features(x16)
                feats = feats[:, 0, :] if len(feats.shape) == 3 else feats.mean(dim=[2,3])
            else:
                out = self.backbone(pixel_values=x16)
                feats = out.last_hidden_state[:, 0, :] if hasattr(out, 'last_hidden_state') else out
            return feats.float()
        else:  # dinov2
            out = self.backbone(pixel_values=x)
            return out.last_hidden_state[:, 0, :]

    def _enable_dropout(self):
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.train()

    @torch.no_grad()
    def extract(self, x, mc_passes=1):
        x = x.float()
        gap = self._forward_features(x)
        if mc_passes == 1:
            self.eval()
            return F.normalize(self.proj(gap), dim=1)
        self._enable_dropout()
        return torch.stack(
            [F.normalize(self.proj(self.dropout(gap)), dim=1) for _ in range(mc_passes)], dim=0
        )

extractor = FeatureExtractor(BACKBONE, FEAT_DIM, DROPOUT_RATE).to(device)
extractor.eval()
train_p = sum(p.numel() for p in extractor.parameters() if p.requires_grad)
print(f'Backbone : {BACKBONE}  |  Trainable params: {train_p:,}')""")

# ── Cell 7: Feature extraction ────────────────────────────────────────────────
md("""## Cell 7 — Feature Extraction with MC Dropout

Outputs:
- `mean_feats` (N, 512) — used for graph construction  
- `feats_mc` (T, N, 512) — used for epistemic uncertainty  
- `u_epi` (N,) — per-sample epistemic uncertainty""")
code("""import numpy as np
import time
from torch.utils.data import Dataset, DataLoader
from PIL import Image

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

class ImageFolderFlat(Dataset):
    EXT = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif'}
    def __init__(self, root):
        self.paths = sorted(
            os.path.join(r, f)
            for r, _, fs in os.walk(root)
            for f in fs if os.path.splitext(f)[1].lower() in self.EXT)
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        return TRANSFORM(Image.open(self.paths[i]).convert('RGB')), self.paths[i]

class SyntheticDataset(Dataset):
    def __init__(self, n=600, seed=42):
        rng = np.random.default_rng(seed)
        centers = [np.array([0.30,0.40,0.50]), np.array([0.60,0.30,0.40]), np.array([0.50,0.60,0.30])]
        labels  = rng.integers(0, 3, n)
        imgs    = []
        for lbl in labels:
            noise = rng.normal(0, 0.08, (3,224,224)).astype(np.float32)
            base  = centers[lbl][:,None,None] * np.ones((3,224,224), np.float32)
            imgs.append(np.clip(base + noise, 0, 1))
        self.imgs, self.labels = imgs, labels.tolist()
        self._norm = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    def __len__(self): return len(self.imgs)
    def __getitem__(self, i):
        return self._norm(torch.from_numpy(self.imgs[i]).float()), str(i)

dataset = (SyntheticDataset(n=N_SYNTHETIC, seed=SEEDS[0])
           if (DATASET == 'synthetic' or DATA_DIR is None)
           else ImageFolderFlat(DATA_DIR))
print(f'Dataset size: {len(dataset)} images')

loader = DataLoader(dataset, batch_size=64, shuffle=False,
                    num_workers=2, pin_memory=(device=='cuda'))

print(f'Extracting features ({MC_PASSES} MC passes)...')
t0 = time.time()
all_passes = [[] for _ in range(MC_PASSES)]
for imgs, _ in loader:
    imgs = imgs.to(device)
    mc   = extractor.extract(imgs, mc_passes=MC_PASSES)
    for t in range(MC_PASSES):
        all_passes[t].append(mc[t].cpu().numpy())

feats_mc   = np.stack([np.concatenate(all_passes[t], axis=0) for t in range(MC_PASSES)], axis=0)
mean_feats = feats_mc.mean(axis=0)
u_epi      = np.mean(np.var(feats_mc, axis=0), axis=1)

print(f'Done in {time.time()-t0:.1f}s')
print(f'mean_feats : {mean_feats.shape}')
print(f'feats_mc   : {feats_mc.shape}')
print(f'u_epi mean : {u_epi.mean():.6f} +/- {u_epi.std():.6f}')""")

# ── Cell 8: Graph construction ────────────────────────────────────────────────
md("""## Cell 8 — kNN Feature-Similarity Graph Construction

Builds a symmetric kNN graph using cosine similarity on the mean features.  
Outputs:
- `edge_index` (2, E) LongTensor
- `edge_weight` (E,) FloatTensor (cosine similarity values)""")
code("""from sklearn.neighbors import NearestNeighbors

print(f'Building kNN graph (k={K_NEIGHBOURS})...')
t0 = time.time()

nbrs = NearestNeighbors(n_neighbors=K_NEIGHBOURS+1, metric='cosine', n_jobs=-1)
nbrs.fit(mean_feats)
dists, indices = nbrs.kneighbors(mean_feats)

seen = {}
for i in range(len(mean_feats)):
    for j_idx in range(1, K_NEIGHBOURS+1):
        j   = int(indices[i, j_idx])
        sim = float(1.0 - dists[i, j_idx])
        key = (min(i,j), max(i,j))
        if key not in seen:
            seen[key] = sim

src = [k[0] for k in seen] + [k[1] for k in seen]
dst = [k[1] for k in seen] + [k[0] for k in seen]
wts = list(seen.values()) * 2

edge_index  = torch.tensor([src, dst], dtype=torch.long).to(device)
edge_weight = torch.tensor(wts,        dtype=torch.float).to(device)

print(f'Nodes: {mean_feats.shape[0]}  |  Edges: {edge_index.shape[1]}  |  {time.time()-t0:.1f}s')
print(f'Mean edge weight (cosine sim): {edge_weight.mean():.4f}')""")

# ── Cell 9: GAT training ──────────────────────────────────────────────────────
md("""## Cell 9 — GAT Encoder Training

Two-layer Graph Attention Network trained with a self-supervised graph  
reconstruction objective. Uses early stopping (patience=20).

Outputs:
- `Z` (N, 128) final GAT embeddings used for clustering""")
code("""import torch.optim as optim

GAT_OUT_DIM      = 128
HIDDEN_PER_HEAD  = 64
N_HEADS_L1       = 8
GAT_LR           = 1e-3
GAT_WD           = 1e-4
PATIENCE         = 20

class GATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, n_heads=8, concat=True, dropout=0.3):
        super().__init__()
        self.n_heads, self.out_dim, self.concat = n_heads, out_dim, concat
        self.W  = nn.Linear(in_dim, out_dim * n_heads, bias=False)
        self.a  = nn.Parameter(torch.empty(1, n_heads, 2*out_dim))
        self.drop = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a)

    def forward(self, h, edge_index):
        N  = h.size(0)
        Wh = self.W(h).view(N, self.n_heads, self.out_dim)
        src, dst = edge_index[0], edge_index[1]
        e = F.leaky_relu(
            (self.a * torch.cat([Wh[src], Wh[dst]], dim=-1)).sum(-1), 0.2)
        alpha = torch.zeros(N, N, self.n_heads, device=h.device)
        alpha[src, dst] = e
        alpha = self.drop(torch.softmax(alpha, dim=1))
        h_out = torch.einsum('ijh,jhd->ihd', alpha, Wh)
        if self.concat:
            return F.elu(h_out.reshape(N, self.n_heads * self.out_dim))
        return F.elu(h_out.mean(dim=1))

class GATEncoder(nn.Module):
    def __init__(self, in_dim=512, hidden_per_head=64, n_heads=8, out_dim=128, dropout=0.3):
        super().__init__()
        self.gat1 = GATLayer(in_dim, hidden_per_head, n_heads, concat=True, dropout=dropout)
        self.bn1  = nn.BatchNorm1d(hidden_per_head * n_heads)
        self.gat2 = GATLayer(hidden_per_head * n_heads, out_dim, 1, concat=False, dropout=dropout)
        self.bn2  = nn.BatchNorm1d(out_dim)

    def forward(self, h, edge_index):
        return self.bn2(self.gat2(self.bn1(self.gat1(h, edge_index)), edge_index))

    def loss(self, z, edge_index, edge_weight, lam=1e-4):
        src, dst = edge_index[0], edge_index[1]
        recon = F.mse_loss(torch.sigmoid((z[src]*z[dst]).sum(1)), edge_weight)
        reg   = sum(p.pow(2).sum() for p in self.parameters())
        return recon + lam * reg

encoder = GATEncoder(FEAT_DIM, HIDDEN_PER_HEAD, N_HEADS_L1, GAT_OUT_DIM, DROPOUT_RATE).to(device)
h0  = torch.tensor(mean_feats, dtype=torch.float, device=device)
opt = optim.Adam(encoder.parameters(), lr=GAT_LR, weight_decay=GAT_WD)

best_loss, wait, best_state = float('inf'), 0, None
history = []

print(f'Training GAT ({GAT_EPOCHS} epochs max, patience={PATIENCE})...')
t0 = time.time()

for epoch in range(1, GAT_EPOCHS+1):
    encoder.train()
    opt.zero_grad()
    z    = encoder(h0, edge_index)
    l    = encoder.loss(z, edge_index, edge_weight, lam=GAT_WD)
    l.backward()
    opt.step()
    val = l.item()
    history.append(val)

    if val < best_loss - 1e-6:
        best_loss, wait = val, 0
        best_state = {k: v.clone() for k, v in encoder.state_dict().items()}
    else:
        wait += 1
        if wait >= PATIENCE:
            print(f'  Early stop at epoch {epoch}  best_loss={best_loss:.6f}')
            break

    if epoch % 20 == 0 or epoch == 1:
        print(f'  Epoch {epoch:>4d}/{GAT_EPOCHS}  loss={val:.6f}')

encoder.load_state_dict(best_state)
encoder.eval()
with torch.no_grad():
    Z = encoder(h0, edge_index).cpu().numpy()

print(f'\\nGAT embeddings shape : {Z.shape}  |  {time.time()-t0:.1f}s')
print(f'Final loss: {best_loss:.6f}')

# Save loss history
np.save(os.path.join(OUT_DIR, 'gat_loss.npy'), np.array(history))""")

# ── Cell 10: Fuzzy C-Means ───────────────────────────────────────────────────
md("""## Cell 10 — Cluster Number Selection + Fuzzy C-Means

Selects optimal `c` by silhouette maximisation over c=2..8,  
then runs FCM with k-means++ init and 10 restarts (best J_m kept).

Outputs:
- `U` (N, c) fuzzy membership matrix
- `hard_labels` (N,) argmax hard assignments
- `centroids` (c, 128) cluster centroids""")
code("""from sklearn.metrics import silhouette_score

FCM_M      = 2.0
FCM_NINIT  = 10
FLAG_PCT   = 90.0
BETA       = 0.5

def fuzzy_cmeans(X, c, m=2.0, max_iter=300, tol=1e-5, n_init=10, seed=0):
    N, d = X.shape
    X_   = X.astype(np.float64)
    best_U, best_V, best_J = None, None, np.inf
    exp = 2.0 / (m - 1.0)
    for run in range(n_init):
        rng = np.random.default_rng(seed + run)
        chosen = [int(rng.integers(N))]
        for _ in range(c - 1):
            dists = np.min(np.stack(
                [np.sum((X_ - X_[i])**2, axis=1) for i in chosen], axis=1), axis=1)
            chosen.append(int(rng.choice(N, p=dists/dists.sum())))
        V = X_[chosen].copy()
        for _ in range(max_iter):
            D = np.stack([np.sum((X_ - V[j])**2, axis=1) for j in range(c)], axis=1).clip(1e-12)
            ratios = (D[:,:,None] / D[:,None,:]) ** exp
            U = 1.0 / ratios.sum(axis=2)
            um = U ** m
            V_new = (um.T @ X_) / um.sum(axis=0)[:,None]
            if np.linalg.norm(V_new - V) < tol:
                V = V_new; break
            V = V_new
        J = float(np.sum((U**m) * np.stack(
            [np.sum((X_ - V[j])**2, axis=1) for j in range(c)], axis=1)))
        if J < best_J:
            best_J, best_U, best_V = J, U.copy(), V.copy()
    return best_U, best_V, best_J

# Cluster number selection
print('Selecting optimal number of clusters c...')
c_range  = range(2, 9)
ss_scores = []
for c in c_range:
    U_tmp, _, _ = fuzzy_cmeans(Z, c=c, m=FCM_M, n_init=3, seed=42)
    hard_tmp    = np.argmax(U_tmp, axis=1)
    ss = silhouette_score(Z, hard_tmp) if len(np.unique(hard_tmp)) > 1 else -1.0
    ss_scores.append(ss)
    print(f'  c={c}  silhouette={ss:.4f}')

best_c = list(c_range)[int(np.argmax(ss_scores))]
print(f'\\nSelected c={best_c} (silhouette={max(ss_scores):.4f})')

# Final FCM run
print(f'\\nRunning Fuzzy C-Means (c={best_c}, m={FCM_M}, n_init={FCM_NINIT})...')
t0 = time.time()
U, centroids, J_m = fuzzy_cmeans(Z, c=best_c, m=FCM_M, n_init=FCM_NINIT, seed=42)
hard_labels = np.argmax(U, axis=1)
print(f'Done in {time.time()-t0:.1f}s  |  J_m={J_m:.4f}')
print(f'Cluster sizes: {[int((hard_labels==c).sum()) for c in range(best_c)]}')""")

# ── Cell 11: Uncertainty scoring ──────────────────────────────────────────────
md("""## Cell 11 — Unified Uncertainty Scoring

Combines epistemic uncertainty (MC dropout) with fuzzy membership entropy  
into a single per-sample score Omega_i.

Samples above the 90th percentile tau are flagged for expert review.""")
code("""def fuzzy_entropy(U, eps=1e-10):
    return -np.sum(U * np.log(U + eps), axis=1)

def unified_uncertainty(u_epi, h_fuzz, beta=0.5):
    def minmax(x): return (x - x.min()) / (x.max() - x.min() + 1e-12)
    return beta * minmax(u_epi) + (1 - beta) * minmax(h_fuzz)

h_fuzz  = fuzzy_entropy(U)
omega   = unified_uncertainty(u_epi, h_fuzz, beta=BETA)
tau     = np.percentile(omega, FLAG_PCT)
flagged = omega > tau

print(f'Fuzzy entropy  : mean={h_fuzz.mean():.4f}  std={h_fuzz.std():.4f}')
print(f'Epistemic u    : mean={u_epi.mean():.6f}  std={u_epi.std():.6f}')
print(f'Omega          : mean={omega.mean():.4f}  std={omega.std():.4f}')
print(f'Tau (90th pct) : {tau:.4f}')
print(f'Flagged        : {flagged.sum()} / {len(flagged)} ({100*flagged.mean():.1f}%)')""")

# ── Cell 12: Evaluation metrics ───────────────────────────────────────────────
md("""## Cell 12 — Evaluation Metrics

Computes internal metrics (Silhouette, DBI, CHS) and, if ground-truth labels
are available, external metrics (ARI, NMI) against known cell types.

Ground-truth labels are loaded from the dataset folder structure
(subdirectory names = class names). They are used **only for post-hoc
evaluation** — never exposed during feature extraction, graph construction,
GAT training, or clustering.""")
code("""from sklearn.metrics import (
    davies_bouldin_score, calinski_harabasz_score,
    adjusted_rand_score, normalized_mutual_info_score
)

# ── Load ground-truth labels if available ─────────────────────────────────────
labels_true = None
if DATASET != 'synthetic' and DATA_DIR and os.path.isdir(DATA_DIR):
    # Infer labels from subdirectory names (standard ImageFolder layout)
    classes = sorted([d for d in os.listdir(DATA_DIR)
                      if os.path.isdir(os.path.join(DATA_DIR, d))])
    if classes:
        path_to_label = {}
        for idx, cls in enumerate(classes):
            cls_dir = os.path.join(DATA_DIR, cls)
            for r, _, fs in os.walk(cls_dir):
                for f in fs:
                    if os.path.splitext(f)[1].lower() in ImageFolderFlat.EXT:
                        path_to_label[os.path.join(r, f)] = idx
        if isinstance(dataset, ImageFolderFlat):
            raw_labels = [path_to_label.get(p, -1) for p in dataset.paths]
            if any(l >= 0 for l in raw_labels):
                labels_true = np.array(raw_labels)
                print(f'Ground-truth labels loaded: {len(classes)} classes -> {classes}')
                print(f'Labeled samples: {(labels_true >= 0).sum()} / {len(labels_true)}')

if labels_true is None:
    # Synthetic: use the known ground-truth from dataset
    if DATASET == 'synthetic' and hasattr(dataset, "labels"):
        labels_true = np.array(dataset.labels)
        print(f'Synthetic ground-truth loaded: {len(np.unique(labels_true))} classes')
    else:
        print('No ground-truth labels available — skipping ARI/NMI.')

def evaluate(Z, labels, tag='', labels_true_ext=None):
    if len(np.unique(labels)) < 2:
        return {'silhouette': float('nan'), 'dbi': float('nan'), 'chs': float('nan')}
    m = {
        'silhouette': float(silhouette_score(Z, labels)),
        'dbi':        float(davies_bouldin_score(Z, labels)),
        'chs':        float(calinski_harabasz_score(Z, labels)),
    }
    if labels_true_ext is not None and len(labels_true_ext) == len(labels):
        valid = labels_true_ext >= 0
        if valid.sum() > 1:
            m['ari'] = float(adjusted_rand_score(labels_true_ext[valid], labels[valid]))
            m['nmi'] = float(normalized_mutual_info_score(labels_true_ext[valid], labels[valid]))
    if tag:
        ari_str = f'  ARI={m["ari"]:.4f}  NMI={m["nmi"]:.4f}' if 'ari' in m else ''
        print(f'  [{tag}] SS={m["silhouette"]:.4f}  DBI={m["dbi"]:.4f}  CHS={m["chs"]:.1f}{ari_str}')
    return m

print('\\nClustering metrics:')
metrics_full      = evaluate(Z, hard_labels, tag='Full dataset',      labels_true_ext=labels_true)
metrics_unflagged = evaluate(Z[~flagged], hard_labels[~flagged], tag='Unflagged subset',
                             labels_true_ext=labels_true[~flagged] if labels_true is not None else None)

print('\\nPer-cluster statistics:')
print(f'{"Cluster":<10} {"Size":<8} {"Pct":<8} {"u_max":<10} {"Omega":<10}')
for c in range(best_c):
    mask    = hard_labels == c
    u_max_c = float(U[mask].max(axis=1).mean())
    omega_c = float(omega[mask].mean())
    print(f'{c:<10} {mask.sum():<8} {100*mask.mean():<8.1f} {u_max_c:<10.3f} {omega_c:<10.4f}')""")

# ── Cell 13: Permutation test ──────────────────────────────────────────────────
md("""## Cell 13 — Permutation Test (Statistical Significance)

Answers: **Is the clustering better than chance?**  
1000 random label permutations are used to estimate the null distribution of ARI.
This is separate from multi-seed stability — it tests significance, not stability.""")
code("""if labels_true is not None and 'ari' in metrics_full:
    from tqdm.auto import tqdm as tqdm_auto
    print('Running permutation test (1000 iterations)...')
    observed_ari = metrics_full['ari']
    valid        = labels_true >= 0
    rng_perm     = np.random.default_rng(42)
    null_aris    = [
        adjusted_rand_score(labels_true[valid],
                            rng_perm.permutation(hard_labels[valid]))
        for _ in tqdm_auto(range(1000), desc='Permutations')
    ]
    null_aris = np.array(null_aris)
    p_value   = float(np.mean(null_aris >= observed_ari))

    print(f'\\nPermutation test results:')
    print(f'  Observed ARI : {observed_ari:.4f}')
    print(f'  Null ARI     : {null_aris.mean():.4f} +/- {null_aris.std():.4f}')
    print(f'  p-value      : {p_value:.4f}')
    if p_value < 0.001:
        print('  Result       : Highly significant (p < 0.001)')
    elif p_value < 0.05:
        print('  Result       : Significant (p < 0.05)')
    else:
        print('  Result       : Not significant at p < 0.05')

    # Save permutation test result
    perm_path = os.path.join(OUT_DIR, 'permutation_test.json')
    import json as _json
    with open(perm_path, 'w') as f:
        _json.dump({
            'observed_ari': observed_ari,
            'null_ari_mean': float(null_aris.mean()),
            'null_ari_std':  float(null_aris.std()),
            'p_value': p_value,
            'n_permutations': 1000
        }, f, indent=2)
    print(f'  Saved: {perm_path}')
else:
    print('Skipping permutation test (no ground-truth labels or ARI not computed).')""")

# ── Cell 13: Save results ─────────────────────────────────────────────────────
md("""## Cell 13 — Save Results

Saves all artefacts to `OUT_DIR` for downstream analysis and multi-seed aggregation.""")
code("""import json as _json

# Save numpy artefacts
np.save(os.path.join(OUT_DIR, 'embeddings.npy'),   Z)
np.save(os.path.join(OUT_DIR, 'memberships.npy'),  U)
np.save(os.path.join(OUT_DIR, 'hard_labels.npy'),  hard_labels)
np.save(os.path.join(OUT_DIR, 'omega.npy'),        omega)
np.save(os.path.join(OUT_DIR, 'mean_feats.npy'),   mean_feats)

# Save JSON summary
results = {
    'dataset':           DATASET,
    'backbone':          BACKBONE,
    'seed':              SEEDS[0],
    'n_samples':         int(len(hard_labels)),
    'n_clusters':        int(best_c),
    'metrics_full':      metrics_full,
    'metrics_unflagged': metrics_unflagged,
    'mean_omega':        float(omega.mean()),
    'std_omega':         float(omega.std()),
    'flag_rate_pct':     float(100 * flagged.mean()),
    'tau':               float(tau),
    'fcm_J_m':           float(J_m),
    'cluster_stats': [
        {'cluster': int(c), 'size': int((hard_labels==c).sum()),
         'pct': float(100*(hard_labels==c).mean()),
         'mean_u_max': float(U[hard_labels==c].max(axis=1).mean()),
         'mean_omega': float(omega[hard_labels==c].mean())}
        for c in range(best_c)
    ]
}

json_path = os.path.join(OUT_DIR, 'results.json')
with open(json_path, 'w') as f:
    _json.dump(results, f, indent=2)

print('Results saved to', OUT_DIR)
print(f'  embeddings.npy     : {Z.shape}')
print(f'  memberships.npy    : {U.shape}')
print(f'  hard_labels.npy    : {hard_labels.shape}')
print(f'  omega.npy          : {omega.shape}')
print(f'  results.json       : {json_path}')
print(f'\\nSilhouette (full)      : {metrics_full["silhouette"]:.4f}')
print(f'Silhouette (unflagged) : {metrics_unflagged["silhouette"]:.4f}')
print(f'Flag rate              : {results["flag_rate_pct"]:.1f}%')""")

# ── Cell 14: t-SNE visualisation ─────────────────────────────────────────────
md("""## Cell 14 — t-SNE Visualisation

Shows feature evolution through the pipeline in 3 panels:  
(A) Raw CNN features → (B) GAT embeddings → (C) Final assignments + ambiguous samples  
(D) Fuzzy membership entropy heatmap""")
code("""import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from sklearn.manifold import TSNE

CLUSTER_COLORS = ['#4A90D9', '#E05C5C', '#50C878', '#F5A623', '#9B59B6']
CMAP_ENT = mcolors.LinearSegmentedColormap.from_list('ent', ['#2196F3','#FFC107','#F44336'])

print('Computing t-SNE projections (this may take a minute)...')
tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)

# Project both mean_feats and GAT embeddings
Z_tsne_feats = tsne.fit_transform(mean_feats)
Z_tsne_gat   = TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(Z)

fig, axes = plt.subplots(1, 4, figsize=(18, 5))
fig.patch.set_facecolor('#FAFAFA')

titles = ['(A) Raw CNN Features', '(B) GAT Embeddings',
          '(C) FuzzyGNN-Clust Assignments', '(D) Membership Entropy']

for idx, (ax, title, emb) in enumerate(zip(axes[:2], titles[:2],
                                           [Z_tsne_feats, Z_tsne_gat])):
    ax.set_facecolor('#F0F0F0')
    for c in range(best_c):
        mask = hard_labels == c
        ax.scatter(emb[mask,0], emb[mask,1], c=CLUSTER_COLORS[c % len(CLUSTER_COLORS)],
                   s=10, alpha=0.6, edgecolors='none', label=f'Cluster {c}')
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_xlabel('dim 1', fontsize=9); ax.set_ylabel('dim 2', fontsize=9)
    ax.spines[['top','right']].set_visible(False)
    if idx == 0: ax.legend(fontsize=8, markerscale=2)

# Panel C: final assignments + flagged
ax = axes[2]
ax.set_facecolor('#F0F0F0')
for c in range(best_c):
    mask = (hard_labels == c) & ~flagged
    ax.scatter(Z_tsne_gat[mask,0], Z_tsne_gat[mask,1],
               c=CLUSTER_COLORS[c % len(CLUSTER_COLORS)], s=10, alpha=0.6,
               edgecolors='none', label=f'Cluster {c}')
ax.scatter(Z_tsne_gat[flagged,0], Z_tsne_gat[flagged,1],
           marker='x', s=25, c='#333333', linewidths=0.8,
           label=f'Ambiguous ({flagged.sum()})', zorder=5)
ax.set_title(titles[2], fontsize=11, fontweight='bold')
ax.set_xlabel('dim 1', fontsize=9); ax.set_ylabel('dim 2', fontsize=9)
ax.spines[['top','right']].set_visible(False)
ax.legend(fontsize=7.5, markerscale=1.5)

# Panel D: entropy heatmap
ax = axes[3]
ax.set_facecolor('#F0F0F0')
sc = ax.scatter(Z_tsne_gat[:,0], Z_tsne_gat[:,1], c=omega,
                cmap=CMAP_ENT, s=10, alpha=0.8, edgecolors='none')
plt.colorbar(sc, ax=ax, shrink=0.85).set_label('Unified Uncertainty', fontsize=9)
ax.set_title(titles[3], fontsize=11, fontweight='bold')
ax.set_xlabel('dim 1', fontsize=9); ax.set_ylabel('dim 2', fontsize=9)
ax.spines[['top','right']].set_visible(False)

fig.suptitle(f'FuzzyGNN-Clust: t-SNE Feature Evolution ({DATASET.upper()})',
             fontsize=13, fontweight='bold')
plt.tight_layout()
tsne_path = os.path.join(OUT_DIR, 'tsne.png')
plt.savefig(tsne_path, dpi=150, bbox_inches='tight')
print(f'Saved: {tsne_path}')
plt.show()""")

# ── Cell 15: UMAP visualisation ───────────────────────────────────────────────
md("""## Cell 15 — UMAP Visualisation

UMAP projection for cross-validation of cluster structure.  
Consistency with t-SNE confirms clusters are not projection artefacts.""")
code("""from umap import UMAP

print('Computing UMAP projections...')
umap_params = dict(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
from sklearn.preprocessing import StandardScaler

Z_umap_feats = UMAP(**umap_params).fit_transform(StandardScaler().fit_transform(mean_feats))
Z_umap_gat   = UMAP(**umap_params).fit_transform(StandardScaler().fit_transform(Z))

fig, axes = plt.subplots(1, 4, figsize=(18, 5))
fig.patch.set_facecolor('#FAFAFA')

for idx, (ax, title, emb) in enumerate(zip(axes[:2],
        ['(A) Raw CNN Features', '(B) GAT Embeddings'],
        [Z_umap_feats, Z_umap_gat])):
    ax.set_facecolor('#F0F0F0')
    for c in range(best_c):
        mask = hard_labels == c
        ax.scatter(emb[mask,0], emb[mask,1], c=CLUSTER_COLORS[c % len(CLUSTER_COLORS)],
                   s=10, alpha=0.6, edgecolors='none', label=f'Cluster {c}')
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_xlabel('UMAP 1', fontsize=9); ax.set_ylabel('UMAP 2', fontsize=9)
    ax.spines[['top','right']].set_visible(False)
    if idx == 0: ax.legend(fontsize=8, markerscale=2)

# Panel C: assignments + flagged
ax = axes[2]
ax.set_facecolor('#F0F0F0')
for c in range(best_c):
    mask = (hard_labels == c) & ~flagged
    ax.scatter(Z_umap_gat[mask,0], Z_umap_gat[mask,1],
               c=CLUSTER_COLORS[c % len(CLUSTER_COLORS)], s=10, alpha=0.6,
               edgecolors='none', label=f'Cluster {c}')
ax.scatter(Z_umap_gat[flagged,0], Z_umap_gat[flagged,1],
           marker='x', s=25, c='#333333', linewidths=0.8,
           label=f'Ambiguous ({flagged.sum()})', zorder=5)
ax.set_title('(C) FuzzyGNN-Clust Assignments', fontsize=11, fontweight='bold')
ax.set_xlabel('UMAP 1', fontsize=9); ax.set_ylabel('UMAP 2', fontsize=9)
ax.spines[['top','right']].set_visible(False)
ax.legend(fontsize=7.5, markerscale=1.5)

# Panel D: entropy heatmap
ax = axes[3]
ax.set_facecolor('#F0F0F0')
sc = ax.scatter(Z_umap_gat[:,0], Z_umap_gat[:,1], c=omega,
                cmap=CMAP_ENT, s=10, alpha=0.8, edgecolors='none')
plt.colorbar(sc, ax=ax, shrink=0.85).set_label('Unified Uncertainty', fontsize=9)
ax.set_title('(D) Membership Entropy', fontsize=11, fontweight='bold')
ax.set_xlabel('UMAP 1', fontsize=9); ax.set_ylabel('UMAP 2', fontsize=9)
ax.spines[['top','right']].set_visible(False)

fig.suptitle(f'FuzzyGNN-Clust: UMAP Feature Evolution ({DATASET.upper()}) - '
             'Consistency with t-SNE confirms cluster structure is not a projection artefact.',
             fontsize=12, fontweight='bold')
plt.tight_layout()
umap_path = os.path.join(OUT_DIR, 'umap.png')
plt.savefig(umap_path, dpi=150, bbox_inches='tight')
print(f'Saved: {umap_path}')
plt.show()""")

# ── Cell 16: GAT loss curve ───────────────────────────────────────────────────
md("""## Cell 16 — GAT Training Loss Curve""")
code("""fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(history, color='#EF5350', lw=2, label='Reconstruction loss')
ax.set_xlabel('Epoch', fontsize=11)
ax.set_ylabel('Loss', fontsize=11)
ax.set_title('GAT Training Convergence', fontsize=12, fontweight='bold')
ax.spines[['top','right']].set_visible(False)
ax.yaxis.grid(True, linestyle='--', alpha=0.5)
ax.legend(fontsize=10)
plt.tight_layout()
loss_path = os.path.join(OUT_DIR, 'gat_loss_curve.png')
plt.savefig(loss_path, dpi=150, bbox_inches='tight')
print(f'Saved: {loss_path}  |  epochs={len(history)}  final_loss={history[-1]:.6f}')
plt.show()""")

# ── Cell 17: Membership analysis ─────────────────────────────────────────────
md("""## Cell 17 — Fuzzy Membership Analysis

(A) Dominant membership distribution per cluster  
(B) Uncertainty score distribution per cluster  
(C) Flag rate vs clustering quality trade-off  
(D) Entropy CDF""")
code("""fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
fig.patch.set_facecolor('#FAFAFA')

# (A) u_max per cluster
ax = axes[0]
u_max = U.max(axis=1)
for c in range(best_c):
    mask = hard_labels == c
    ax.hist(u_max[mask], bins=30, color=CLUSTER_COLORS[c % len(CLUSTER_COLORS)],
            alpha=0.65, density=True, label=f'Cluster {c}')
ax.axvline(u_max.mean(), color='black', linestyle='--', lw=1.5,
           label=f'Mean={u_max.mean():.3f}')
ax.set_xlabel('Dominant Membership u_max', fontsize=10)
ax.set_ylabel('Density', fontsize=10)
ax.set_title('(A) Dominant Membership', fontsize=11, fontweight='bold')
ax.spines[['top','right']].set_visible(False)
ax.legend(fontsize=8)

# (B) omega per cluster
ax = axes[1]
for c in range(best_c):
    mask = hard_labels == c
    ax.hist(omega[mask], bins=30, color=CLUSTER_COLORS[c % len(CLUSTER_COLORS)],
            alpha=0.65, density=True, label=f'Cluster {c}')
ax.axvline(tau, color='black', linestyle='--', lw=1.5, label=f'tau={tau:.3f}')
ax.set_xlabel('Unified Uncertainty Omega', fontsize=10)
ax.set_ylabel('Density', fontsize=10)
ax.set_title('(B) Uncertainty per Cluster', fontsize=11, fontweight='bold')
ax.spines[['top','right']].set_visible(False)
ax.legend(fontsize=8)

# (C) flag rate vs silhouette trade-off
ax = axes[2]
pcts = np.arange(70, 99, 3)
ss_vals = []
for pct in pcts:
    t   = np.percentile(omega, pct)
    msk = omega <= t
    if msk.sum() > best_c and len(np.unique(hard_labels[msk])) > 1:
        ss_vals.append(silhouette_score(Z[msk], hard_labels[msk]))
    else:
        ss_vals.append(np.nan)
ax.plot(100-pcts, ss_vals, 'o-', color='#EF5350', lw=2, ms=7,
        markerfacecolor='white', markeredgewidth=2)
ax.axvline(100-FLAG_PCT, color='gray', linestyle=':', lw=1.5,
           label=f'Selected ({100-FLAG_PCT:.0f}%)')
ax.set_xlabel('Flag Rate (%)', fontsize=10)
ax.set_ylabel('Silhouette (unflagged)', fontsize=10)
ax.set_title('(C) Flag Rate vs Quality', fontsize=11, fontweight='bold')
ax.spines[['top','right']].set_visible(False)
ax.legend(fontsize=9)
ax.yaxis.grid(True, linestyle='--', alpha=0.5)

# (D) Entropy CDF
ax = axes[3]
sorted_omega = np.sort(omega)
cdf = np.arange(1, len(sorted_omega)+1) / len(sorted_omega)
ax.plot(sorted_omega, cdf, color='#1565C0', lw=2.5, label='FuzzyGNN-Clust')
ax.axvline(tau, color='#EF5350', linestyle=':', lw=1.8, label=f'tau (90th pct)')
ax.fill_betweenx([0,1], tau, sorted_omega.max(), alpha=0.08,
                 color='#EF5350', label='Flagged region')
ax.set_xlabel('Unified Uncertainty Omega', fontsize=10)
ax.set_ylabel('Cumulative Probability', fontsize=10)
ax.set_title('(D) Uncertainty CDF', fontsize=11, fontweight='bold')
ax.spines[['top','right']].set_visible(False)
ax.legend(fontsize=8)
ax.yaxis.grid(True, linestyle='--', alpha=0.5)

fig.suptitle(f'FuzzyGNN-Clust: Membership and Uncertainty Analysis ({DATASET.upper()})',
             fontsize=13, fontweight='bold')
plt.tight_layout()
membership_path = os.path.join(OUT_DIR, 'membership_analysis.png')
plt.savefig(membership_path, dpi=150, bbox_inches='tight')
print(f'Saved: {membership_path}')
plt.show()""")

# ── Cell 18: Multi-seed loop ─────────────────────────────────────────────────
md("""## Cell 18 — Multi-Seed Reproducibility Runs

Runs the full pipeline for each seed in `SEEDS`.  
If `SEEDS = [42]` (default) this cell runs once.  
Set `SEEDS = [42, 123, 256, 512, 1024]` in Cell 4 for full reproducibility.

**Note**: Features are re-extracted per seed only if backbone has dropout.  
GAT and FCM are re-initialised per seed. Results saved per-seed to `OUT_DIR`.""")
code("""all_seed_results = []

for seed in SEEDS:
    print(f'\\n{\'=\'*55}')
    print(f'  SEED {seed}')
    print(f'{\'=\'*55}')

    seed_dir = os.path.join(OUT_DIR, f'seed_{seed}')
    os.makedirs(seed_dir, exist_ok=True)

    # Fix all random states
    import random
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if device == 'cuda':
        torch.cuda.manual_seed_all(seed)

    # --- GAT (re-initialise and retrain) ---
    enc = GATEncoder(FEAT_DIM, HIDDEN_PER_HEAD, N_HEADS_L1,
                     GAT_OUT_DIM, DROPOUT_RATE).to(device)
    opt_s = optim.Adam(enc.parameters(), lr=GAT_LR, weight_decay=GAT_WD)
    bl, wt, bs = float('inf'), 0, None
    hist_s = []
    for epoch in range(1, GAT_EPOCHS+1):
        enc.train()
        opt_s.zero_grad()
        z_s = enc(h0, edge_index)
        l_s = enc.loss(z_s, edge_index, edge_weight, lam=GAT_WD)
        l_s.backward(); opt_s.step()
        v = l_s.item(); hist_s.append(v)
        if v < bl - 1e-6:
            bl, wt = v, 0
            bs = {k: vv.clone() for k, vv in enc.state_dict().items()}
        else:
            wt += 1
            if wt >= PATIENCE: break
    enc.load_state_dict(bs); enc.eval()
    with torch.no_grad():
        Z_s = enc(h0, edge_index).cpu().numpy()

    # --- Cluster selection + FCM ---
    best_c_s, ss_s = 2, -1.0
    for c in range(2, 9):
        U_tmp, _, _ = fuzzy_cmeans(Z_s, c=c, m=FCM_M, n_init=3, seed=seed)
        hard_tmp    = np.argmax(U_tmp, axis=1)
        if len(np.unique(hard_tmp)) > 1:
            ss = silhouette_score(Z_s, hard_tmp)
            if ss > ss_s: ss_s, best_c_s = ss, c
    U_s, _, J_s = fuzzy_cmeans(Z_s, c=best_c_s, m=FCM_M,
                               n_init=FCM_NINIT, seed=seed)
    hard_s = np.argmax(U_s, axis=1)

    # --- Uncertainty ---
    h_fuzz_s = fuzzy_entropy(U_s)
    omega_s  = unified_uncertainty(u_epi, h_fuzz_s, beta=BETA)
    tau_s    = np.percentile(omega_s, FLAG_PCT)
    flagged_s= omega_s > tau_s

    # --- Metrics ---
    m_full = evaluate(Z_s, hard_s)
    m_unfl = evaluate(Z_s[~flagged_s], hard_s[~flagged_s])

    res = {
        'seed': seed, 'n_clusters': best_c_s,
        'silhouette': m_full['silhouette'], 'dbi': m_full['dbi'], 'chs': m_full['chs'],
        'ari': m_full.get('ari', None), 'nmi': m_full.get('nmi', None),
        'silhouette_unflagged': m_unfl['silhouette'],
        'mean_omega': float(omega_s.mean()), 'std_omega': float(omega_s.std()),
        'flag_rate_pct': float(100*flagged_s.mean()),
    }
    all_seed_results.append(res)

    # Save per-seed artefacts
    import json as _json
    np.save(os.path.join(seed_dir, 'embeddings.npy'),  Z_s)
    np.save(os.path.join(seed_dir, 'memberships.npy'), U_s)
    np.save(os.path.join(seed_dir, 'hard_labels.npy'), hard_s)
    np.save(os.path.join(seed_dir, 'omega.npy'),       omega_s)
    with open(os.path.join(seed_dir, 'results.json'), 'w') as f:
        _json.dump(res, f, indent=2)

    print(f'  c={best_c_s}  SS={res["silhouette"]:.4f}  '
          f'DBI={res["dbi"]:.4f}  '
          + (f'ARI={res["ari"]:.4f}  NMI={res["nmi"]:.4f}  ' if res["ari"] is not None else '')
          + f'Flag={res["flag_rate_pct"]:.1f}%')

print(f'\\nAll {len(SEEDS)} seed(s) complete.')""")

# ── Cell 19: Aggregate results ────────────────────────────────────────────────
md("""## Cell 19 — Aggregate Results Across Seeds

Computes mean ± std across all seeds.  
This is the table to report in the manuscript once real data runs are complete.""")
code("""import json as _json

if len(all_seed_results) == 0:
    print('No seed results found. Run Cell 18 first.')
else:
    keys = ['silhouette','dbi','chs','ari','nmi','silhouette_unflagged','mean_omega','flag_rate_pct']
    agg  = {}
    for k in keys:
        vals = [r[k] for r in all_seed_results if r.get(k) is not None and not (isinstance(r[k], float) and np.isnan(r[k]))]
        if vals:
            agg[k] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals)), 'values': vals}

    print(f'Dataset  : {DATASET.upper()}  |  Backbone: {BACKBONE}')
    print(f'Seeds    : {[r["seed"] for r in all_seed_results]}')
    print(f'n_clusters (most common): '
          f'{max(set([r["n_clusters"] for r in all_seed_results]), key=[r["n_clusters"] for r in all_seed_results].count)}')
    print()
    print(f'{"Metric":<28} {"Mean":>10}  {"Std":>10}')
    print('-' * 52)
    labels = {
        'silhouette':           'Silhouette Score (full)',
        'dbi':                  'Davies-Bouldin Index',
        'chs':                  'Calinski-Harabasz Score',
        'ari':                  'Adjusted Rand Index',
        'nmi':                  'Normalized Mutual Info',
        'silhouette_unflagged': 'Silhouette (unflagged)',
        'mean_omega':           'Mean Omega',
        'flag_rate_pct':        'Flag Rate (%)',
    }
    for k, lbl in labels.items():
        if k in agg:
            print(f'{lbl:<28} {agg[k]["mean"]:>10.4f}  {agg[k]["std"]:>10.4f}')

    # Save aggregated results
    agg_path = os.path.join(OUT_DIR, 'aggregated_results.json')
    with open(agg_path, 'w') as f:
        _json.dump({'dataset': DATASET, 'backbone': BACKBONE,
                    'seeds': [r['seed'] for r in all_seed_results],
                    'per_seed': all_seed_results, 'aggregated': agg}, f, indent=2)
    print(f'\\nSaved: {agg_path}')""")

# ── Cell 19b: Ablation studies ────────────────────────────────────────────────
md("""## Cell 19b — Ablation Studies (Real Data)

Runs systematic ablation over:
- **k** (kNN graph size): 5, 10, 15, 20, 30
- **m** (FCM fuzziness): 1.5, 2.0, 2.5, 3.0
- **beta** (uncertainty weighting): 0.0, 0.25, 0.50, 0.75, 1.0
- **GAT depth x heads**: 1x4, 1x8, 2x4, 2x8, 3x8, 4x8

For k and GAT ablations the graph/encoder is rebuilt. For m and beta only FCM/uncertainty is recomputed.

**Prerequisite**: Run Cells 1-9 first to compute `mean_feats`, `edge_index`, `edge_weight`, `h0`.

Results saved to `OUT_DIR/ablation/` and used to regenerate Figure 4.""")
code("""import json as _json
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns

abl_dir = os.path.join(OUT_DIR, 'ablation')
os.makedirs(abl_dir, exist_ok=True)

# ── Helper: train GAT with given arch ────────────────────────────────────────
def run_gat(in_dim, hidden, n_heads, out_dim, n_layers, h0, edge_index, edge_weight):
    class FlexGAT(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList()
            self.bns    = nn.ModuleList()
            dims = [in_dim] + [hidden * n_heads] * (n_layers - 1) + [out_dim]
            for i in range(n_layers):
                concat = (i < n_layers - 1)
                heads  = n_heads if concat else 1
                self.layers.append(GATLayer(dims[i], hidden if concat else out_dim,
                                            n_heads=heads, concat=concat, dropout=0.3))
                self.bns.append(nn.BatchNorm1d(hidden * n_heads if concat else out_dim))
        def forward(self, h, ei):
            for layer, bn in zip(self.layers, self.bns):
                h = bn(layer(h, ei))
            return h
        def loss(self, z, ei, ew, lam=1e-4):
            s, d = ei[0], ei[1]
            return F.mse_loss(torch.sigmoid((z[s]*z[d]).sum(1)), ew) + lam * sum(p.pow(2).sum() for p in self.parameters())

    enc = FlexGAT().to(device)
    opt = optim.Adam(enc.parameters(), lr=1e-3, weight_decay=1e-4)
    bl, wt, bs = float('inf'), 0, None
    for epoch in range(GAT_EPOCHS):
        enc.train(); opt.zero_grad()
        z = enc(h0, edge_index)
        l = enc.loss(z, edge_index, edge_weight); l.backward(); opt.step()
        v = l.item()
        if v < bl - 1e-6: bl, wt, bs = v, 0, {k: vv.clone() for k, vv in enc.state_dict().items()}
        else:
            wt += 1
            if wt >= PATIENCE: break
    enc.load_state_dict(bs); enc.eval()
    with torch.no_grad(): return enc(h0, edge_index).cpu().numpy()

# ── Helper: run FCM + evaluate ────────────────────────────────────────────────
def abl_evaluate(Z_a, c=3, m=2.0, n_init=5, seed=42):
    U_a, _, _ = fuzzy_cmeans(Z_a, c=c, m=m, n_init=n_init, seed=seed)
    hard_a    = np.argmax(U_a, axis=1)
    if len(np.unique(hard_a)) < 2: return None, None, None
    ss = float(silhouette_score(Z_a, hard_a))
    db = float(davies_bouldin_score(Z_a, hard_a))
    ch = float(calinski_harabasz_score(Z_a, hard_a))
    return ss, db, ch

print('Running ablation studies...')
ablation_results = {}

# ── Ablation 1: kNN k ─────────────────────────────────────────────────────────
print('\\n[1/4] Effect of k...')
k_vals = [5, 10, 15, 20, 30]
k_results = []
for k_val in k_vals:
    nbrs2 = NearestNeighbors(n_neighbors=k_val+1, metric='cosine', n_jobs=-1)
    nbrs2.fit(mean_feats); d2, i2 = nbrs2.kneighbors(mean_feats)
    seen2 = {}
    for i in range(len(mean_feats)):
        for j_idx in range(1, k_val+1):
            j = int(i2[i, j_idx]); sim = float(1.0 - d2[i, j_idx])
            key = (min(i,j), max(i,j))
            if key not in seen2: seen2[key] = sim
    src2 = [k[0] for k in seen2] + [k[1] for k in seen2]
    dst2 = [k[1] for k in seen2] + [k[0] for k in seen2]
    wts2 = list(seen2.values()) * 2
    ei2 = torch.tensor([src2, dst2], dtype=torch.long).to(device)
    ew2 = torch.tensor(wts2, dtype=torch.float).to(device)
    Z_k = run_gat(FEAT_DIM, HIDDEN_PER_HEAD, N_HEADS_L1, GAT_OUT_DIM, 2, h0, ei2, ew2)
    ss, db, ch = abl_evaluate(Z_k, c=best_c)
    k_results.append({'k': k_val, 'silhouette': ss, 'dbi': db, 'chs': ch})
    print(f'  k={k_val}  SS={ss:.4f}  DBI={db:.4f}')
ablation_results['k'] = k_results

# ── Ablation 2: FCM fuzziness m ───────────────────────────────────────────────
print('\\n[2/4] Effect of m...')
m_vals = [1.5, 2.0, 2.5, 3.0]
m_results = []
for m_val in m_vals:
    U_m, _, _ = fuzzy_cmeans(Z, c=best_c, m=m_val, n_init=FCM_NINIT, seed=42)
    hard_m = np.argmax(U_m, axis=1)
    ss, db, ch = abl_evaluate(Z, c=best_c, m=m_val)
    u_max_m = float(U_m.max(axis=1).mean())
    h_m = fuzzy_entropy(U_m)
    om_m = unified_uncertainty(u_epi, h_m)
    m_results.append({'m': m_val, 'silhouette': ss, 'dbi': db, 'u_max': u_max_m, 'omega': float(om_m.mean())})
    print(f'  m={m_val}  SS={ss:.4f}  u_max={u_max_m:.3f}')
ablation_results['m'] = m_results

# ── Ablation 3: GAT depth x heads ─────────────────────────────────────────────
print('\\n[3/4] Effect of GAT depth x heads...')
gat_configs = [(1,4),(1,8),(2,4),(2,8),(3,8),(4,8)]
gat_results = []
for n_layers, n_heads in gat_configs:
    t0 = time.time()
    Z_g = run_gat(FEAT_DIM, HIDDEN_PER_HEAD, n_heads, GAT_OUT_DIM, n_layers, h0, edge_index, edge_weight)
    elapsed = time.time() - t0
    ss, db, ch = abl_evaluate(Z_g, c=best_c)
    gat_results.append({'layers': n_layers, 'heads': n_heads, 'silhouette': ss, 'time_min': elapsed/60})
    print(f'  L={n_layers} H={n_heads}  SS={ss:.4f}  time={elapsed/60:.1f}min')
ablation_results['gat'] = gat_results

# ── Ablation 4: beta sensitivity ──────────────────────────────────────────────
print('\\n[4/4] Effect of beta...')
beta_vals = [0.0, 0.25, 0.50, 0.75, 1.0]
beta_results = []
h_fuzz_fixed = fuzzy_entropy(U)
for beta_val in beta_vals:
    om_b   = unified_uncertainty(u_epi, h_fuzz_fixed, beta=beta_val)
    tau_b  = np.percentile(om_b, FLAG_PCT)
    flag_b = om_b > tau_b
    ss_unfl, _, _ = abl_evaluate(Z[~flag_b], c=best_c, n_init=3) if (~flag_b).sum() > best_c else (None, None, None)
    beta_results.append({'beta': beta_val, 'mean_omega': float(om_b.mean()),
                         'flag_rate': float(100*flag_b.mean()), 'silhouette_unflagged': ss_unfl})
    print(f'  beta={beta_val}  SS_unfl={ss_unfl:.4f}  Omega={om_b.mean():.4f}')
ablation_results['beta'] = beta_results

# ── Save ablation results ─────────────────────────────────────────────────────
abl_path = os.path.join(abl_dir, 'ablation_results.json')
with open(abl_path, 'w') as f:
    _json.dump(ablation_results, f, indent=2)
print(f'\\nAblation results saved: {abl_path}')

# ── Plot ablation figure (Figure 4) ──────────────────────────────────────────
ACCENT = '#EF5350'; BLUE = '#1565C0'; GREEN = '#2E7D32'
fig = plt.figure(figsize=(18, 10))
fig.patch.set_facecolor('#FAFAFA')

# Panel A: k effect
ax1 = fig.add_subplot(2, 4, 1)
k_ss = [r['silhouette'] for r in k_results]
k_db = [r['dbi'] for r in k_results]
ax1.plot(k_vals, k_ss, 'o-', color=ACCENT, lw=2.2, ms=8, markerfacecolor='white', markeredgewidth=2, label='Silhouette')
ax1b = ax1.twinx()
ax1b.plot(k_vals, k_db, 's--', color=BLUE, lw=2.0, ms=7, markerfacecolor='white', markeredgewidth=2, label='DBI')
ax1.axvline(K_NEIGHBOURS, color='gray', linestyle=':', lw=1.5)
ax1.set_xlabel('kNN Neighbourhood k', fontsize=10); ax1.set_ylabel('Silhouette', fontsize=10, color=ACCENT)
ax1b.set_ylabel('DBI', fontsize=10, color=BLUE)
ax1.set_title('(A) Effect of k', fontsize=11, fontweight='bold'); ax1.set_facecolor('#F5F5F5')
ax1.tick_params(axis='y', labelcolor=ACCENT); ax1b.tick_params(axis='y', labelcolor=BLUE)

# Panel B: m effect
ax2 = fig.add_subplot(2, 4, 2)
m_ss  = [r['silhouette'] for r in m_results]
m_umax= [r['u_max'] for r in m_results]
ax2.plot([r['m'] for r in m_results], m_ss, 'o-', color=ACCENT, lw=2.2, ms=8, markerfacecolor='white', markeredgewidth=2)
ax2b = ax2.twinx()
ax2b.plot([r['m'] for r in m_results], m_umax, 's--', color=GREEN, lw=2.0, ms=7, markerfacecolor='white', markeredgewidth=2)
ax2.axvline(FCM_M, color='gray', linestyle=':', lw=1.5)
ax2.set_xlabel('Fuzziness m', fontsize=10); ax2.set_ylabel('Silhouette', fontsize=10, color=ACCENT)
ax2b.set_ylabel('Mean u_max', fontsize=10, color=GREEN)
ax2.set_title('(B) Effect of m', fontsize=11, fontweight='bold'); ax2.set_facecolor('#F5F5F5')
ax2.tick_params(axis='y', labelcolor=ACCENT); ax2b.tick_params(axis='y', labelcolor=GREEN)

# Panel C: GAT heatmap
ax3 = fig.add_subplot(2, 4, 3)
gat_layers_u = sorted(set(r['layers'] for r in gat_results))
gat_heads_u  = sorted(set(r['heads']  for r in gat_results))
gat_matrix   = np.full((len(gat_layers_u), len(gat_heads_u)), np.nan)
for r in gat_results:
    i = gat_layers_u.index(r['layers'])
    j = gat_heads_u.index(r['heads'])
    gat_matrix[i, j] = r['silhouette']
im = ax3.imshow(gat_matrix, cmap=sns.color_palette('YlOrRd', as_cmap=True), aspect='auto',
                vmin=np.nanmin(gat_matrix), vmax=np.nanmax(gat_matrix))
ax3.set_xticks(range(len(gat_heads_u))); ax3.set_xticklabels([f'{h} heads' for h in gat_heads_u], fontsize=9)
ax3.set_yticks(range(len(gat_layers_u))); ax3.set_yticklabels([f'{l} layer{"s" if l>1 else ""}' for l in gat_layers_u], fontsize=9)
for i in range(len(gat_layers_u)):
    for j in range(len(gat_heads_u)):
        if not np.isnan(gat_matrix[i,j]):
            ax3.text(j, i, f'{gat_matrix[i,j]:.3f}', ha='center', va='center', fontsize=10,
                     fontweight='bold', color='white' if gat_matrix[i,j] > np.nanpercentile(gat_matrix,60) else 'black')
plt.colorbar(im, ax=ax3, shrink=0.85, label='Silhouette')
ax3.set_title('(C) GAT Depth x Heads', fontsize=11, fontweight='bold')

# Panel D: beta
ax4 = fig.add_subplot(2, 4, 4)
beta_ss_unfl = [r['silhouette_unflagged'] for r in beta_results]
bars = ax4.bar([str(r['beta']) for r in beta_results], beta_ss_unfl,
               color=['#90CAF9' if r['beta'] != 0.50 else ACCENT for r in beta_results],
               edgecolor='white', linewidth=1.5)
for bar, val in zip(bars, beta_ss_unfl):
    if val: ax4.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.001, f'{val:.3f}',
                     ha='center', va='bottom', fontsize=9, fontweight='bold')
ax4.set_xlabel('Beta (uncertainty weight)', fontsize=10); ax4.set_ylabel('Silhouette (unflagged)', fontsize=9)
ax4.set_title('(D) Effect of Beta', fontsize=11, fontweight='bold'); ax4.set_facecolor('#F5F5F5')
ax4.spines[['top','right']].set_visible(False); ax4.yaxis.grid(True, linestyle='--', alpha=0.5)

fig.suptitle(f'FuzzyGNN-Clust: Ablation Studies ({DATASET.upper()}, {BACKBONE})',
             fontsize=14, fontweight='bold')
plt.tight_layout()
abl_fig_path = os.path.join(OUT_DIR, 'figure4_ablation_real.png')
plt.savefig(abl_fig_path, dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
print(f'Figure 4 saved: {abl_fig_path}')
plt.show()""")

# ── Cell 20: Package and download ───────────────────────────────────────────
md("""## Cell 20 — Package Everything into a Single ZIP

Zips all results into one file for one-click download.  
This is the most important cell — run it before your Colab session ends.""")
code("""import shutil, zipfile, datetime

# Upgrade all figures to 300 dpi publication quality
for png in ['tsne.png', 'umap.png', 'gat_loss_curve.png', 'membership_analysis.png']:
    src = os.path.join(OUT_DIR, png)
    if os.path.exists(src):
        # Re-save at 300 dpi by loading and resaving
        from PIL import Image as PILImage
        img = PILImage.open(src)
        img.save(src.replace('.png', '_300dpi.png'), dpi=(300,300))

# Write a plain-text summary report
report_path = os.path.join(OUT_DIR, 'experiment_report.txt')
with open(report_path, 'w') as f:
    f.write('FuzzyGNN-Clust Experiment Report\n')
    f.write('=' * 50 + '\n')
    f.write(f'Date      : {datetime.datetime.now().strftime("%Y-%m-%d %H:%M")}\n')
    f.write(f'Dataset   : {DATASET.upper()}\n')
    f.write(f'Backbone  : {BACKBONE}\n')
    f.write(f'Seeds     : {SEEDS}\n')
    f.write(f'N samples : {len(hard_labels)}\n')
    f.write(f'N clusters: {best_c}\n')
    f.write('\nMetrics (primary seed):\n')
    f.write(f'  Silhouette (full)      : {metrics_full["silhouette"]:.4f}\n')
    f.write(f'  Silhouette (unflagged) : {metrics_unflagged["silhouette"]:.4f}\n')
    f.write(f'  Davies-Bouldin         : {metrics_full["dbi"]:.4f}\n')
    f.write(f'  Calinski-Harabasz      : {metrics_full["chs"]:.1f}\n')
    f.write(f'  Mean Omega             : {omega.mean():.4f} +/- {omega.std():.4f}\n')
    f.write(f'  Flag rate              : {100*flagged.mean():.1f}%\n')
    f.write('\nPer-cluster stats:\n')
    for c in range(best_c):
        mask = hard_labels == c
        f.write(f'  Cluster {c}: n={mask.sum()} ({100*mask.mean():.1f}%)  '
                f'u_max={U[mask].max(axis=1).mean():.3f}  '
                f'omega={omega[mask].mean():.4f}\n')
    if len(all_seed_results) > 1:
        f.write('\nMulti-seed aggregated results:\n')
        for k, lbl in [('silhouette','Silhouette'),('dbi','DBI'),
                       ('chs','CHS'),('flag_rate_pct','Flag Rate %')]:
            vals = [r[k] for r in all_seed_results]
            f.write(f'  {lbl:<20}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}\n')
    f.write('\nOutput files:\n')
    for root, dirs, files in os.walk(OUT_DIR):
        for fname in sorted(files):
            if fname != 'experiment_report.txt':
                fpath = os.path.join(root, fname)
                rel   = os.path.relpath(fpath, OUT_DIR)
                f.write(f'  {rel}\n')

print(f'Report written: {report_path}')

# Create ZIP
tag      = f'{DATASET}_{BACKBONE}_{datetime.datetime.now().strftime("%Y%m%d_%H%M")}'
zip_path = f'/content/{tag}_results.zip'
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
    for root, dirs, files in os.walk(OUT_DIR):
        for fname in files:
            fpath = os.path.join(root, fname)
            arcname = os.path.join(tag, os.path.relpath(fpath, OUT_DIR))
            zf.write(fpath, arcname)

zip_size = os.path.getsize(zip_path) / (1024*1024)
print(f'ZIP created: {zip_path}  ({zip_size:.1f} MB)')
print()
print('*** DOWNLOAD THIS FILE NOW via Files panel (left sidebar) ***')
print(f'*** File: {zip_path} ***')""")

# ── Cell 21: Optional Google Drive save ──────────────────────────────────────
md("""## Cell 21 — Optional: Save to Google Drive

Run this cell to permanently save results to your Google Drive.  
This protects against Colab session expiry.

Skip if you already downloaded the ZIP in Cell 20.""")
code("""SAVE_TO_DRIVE = False  # Set True to enable

if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    drive_dir = f'/content/drive/MyDrive/FuzzyGNN_Results/{tag}'
    os.makedirs(drive_dir, exist_ok=True)

    # Copy ZIP to Drive
    import shutil
    shutil.copy(zip_path, drive_dir)
    print(f'ZIP copied to Google Drive: {drive_dir}')

    # Also copy individual key files
    for fname in ['results.json', 'aggregated_results.json',
                  'experiment_report.txt', 'tsne.png', 'umap.png',
                  'membership_analysis.png', 'gat_loss_curve.png']:
        src = os.path.join(OUT_DIR, fname)
        if os.path.exists(src):
            shutil.copy(src, drive_dir)
            print(f'  Copied: {fname}')
else:
    print('Google Drive save skipped. Set SAVE_TO_DRIVE=True to enable.')""")

# ── Cell 22: Final summary ────────────────────────────────────────────────────
md("""## Cell 22 — Final Summary""")
code("""print('=' * 60)
print('  FuzzyGNN-Clust Experiment Complete')
print('=' * 60)
print(f'  Dataset  : {DATASET.upper()}')
print(f'  Backbone : {BACKBONE}')
print(f'  Seeds    : {SEEDS}')
print()
print(f'  Silhouette (full)      : {metrics_full["silhouette"]:.4f}')
print(f'  Silhouette (unflagged) : {metrics_unflagged["silhouette"]:.4f}')
print(f'  Davies-Bouldin         : {metrics_full["dbi"]:.4f}')
print(f'  Calinski-Harabasz      : {metrics_full["chs"]:.1f}')
print(f'  Mean Omega             : {omega.mean():.4f} +/- {omega.std():.4f}')
print(f'  Flag rate              : {100*flagged.mean():.1f}%')
print()
print('  Files to download:')
print(f'    /content/{tag}_results.zip  <- everything')
for fname in ['tsne.png','umap.png','membership_analysis.png',
              'aggregated_results.json','experiment_report.txt']:
    fpath = os.path.join(OUT_DIR, fname)
    if os.path.exists(fpath):
        print(f'    {fpath}')
print()
print('  Next steps for manuscript:')
print('  1. Add mean+-std from aggregated_results.json to Tables 1-2')
print('  2. Replace figure3_tsne.png with tsne.png (from OUT_DIR)')
print('  3. Replace figure6_umap.png with umap.png (from OUT_DIR)')
print('  4. Re-run with BACKBONE=dinov2 for foundation model comparison')
print('=' * 60)""")



# ── Write notebook ─────────────────────────────────────────────────────────────
with open('FuzzyGNN_Clust_Experiment.ipynb', 'w') as f:
    json.dump(NB, f, indent=1)

print(f'Notebook written: FuzzyGNN_Clust_Experiment.ipynb  ({len(NB["cells"])} cells)')



