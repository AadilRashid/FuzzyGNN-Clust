"""
utils.py — Data loading, Fuzzy C-Means, uncertainty scoring, and evaluation metrics.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score


# ── Dataset ───────────────────────────────────────────────────────────────────

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


class ImageFolderFlat(Dataset):
    """Loads all images recursively from a root directory."""

    EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif'}

    def __init__(self, root: str):
        self.paths = []
        for dirpath, _, fnames in os.walk(root):
            for f in sorted(fnames):
                if os.path.splitext(f)[1].lower() in self.EXTENSIONS:
                    self.paths.append(os.path.join(dirpath, f))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        return TRANSFORM(img), self.paths[idx]


class SyntheticDataset(Dataset):
    """
    Synthetic fallback: N images drawn from 3 Gaussian blobs in pixel space.
    Allows full pipeline smoke-testing without real data.
    """

    def __init__(self, n: int = 600, seed: int = 42):
        rng = np.random.default_rng(seed)
        centers = [
            np.array([0.30, 0.40, 0.50]),
            np.array([0.60, 0.30, 0.40]),
            np.array([0.50, 0.60, 0.30]),
        ]
        labels = rng.integers(0, 3, n)
        imgs = []
        for lbl in labels:
            noise = rng.normal(0, 0.08, (3, 224, 224)).astype(np.float32)
            base  = centers[lbl][:, None, None] * np.ones((3, 224, 224), dtype=np.float32)
            imgs.append(np.clip(base + noise, 0.0, 1.0))
        self.imgs   = imgs
        self.labels = labels.tolist()
        self._norm  = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        t = torch.from_numpy(self.imgs[idx]).float()
        return self._norm(t), str(idx)


def get_dataset(data_dir: str | None, n_synthetic: int = 600):
    """Return (dataset, is_synthetic)."""
    if data_dir and os.path.isdir(data_dir):
        ds = ImageFolderFlat(data_dir)
        if len(ds) > 0:
            print(f"[data] Loaded {len(ds)} images from {data_dir}")
            return ds, False
    print("[data] No valid data_dir — using synthetic dataset for demonstration.")
    return SyntheticDataset(n_synthetic), True


# ── Fuzzy C-Means ─────────────────────────────────────────────────────────────

def fuzzy_cmeans(
    X: np.ndarray,
    c: int,
    m: float = 2.0,
    max_iter: int = 300,
    tol: float = 1e-5,
    n_init: int = 10,
    seed: int = 0,
) -> tuple:
    """
    Fuzzy C-Means with k-means++ initialisation and multiple restarts.

    Returns
    -------
    U         : (N, c) membership matrix
    centroids : (c, d) cluster centroids
    J_m       : final objective value (best across restarts)
    """
    N, d = X.shape
    X_ = X.astype(np.float64)
    best_U, best_V, best_J = None, None, np.inf

    for run in range(n_init):
        rng = np.random.default_rng(seed + run)

        # k-means++ init
        chosen = [int(rng.integers(N))]
        for _ in range(c - 1):
            dists = np.min(
                np.stack([np.sum((X_ - X_[i]) ** 2, axis=1) for i in chosen], axis=1),
                axis=1,
            )
            probs = dists / dists.sum()
            chosen.append(int(rng.choice(N, p=probs)))
        V = X_[chosen].copy()

        exp = 2.0 / (m - 1.0)
        for _ in range(max_iter):
            # membership update
            dists = np.stack(
                [np.sum((X_ - V[j]) ** 2, axis=1) for j in range(c)], axis=1
            ).clip(1e-12)                                   # (N, c)
            ratios = (dists[:, :, None] / dists[:, None, :]) ** exp  # (N, c, c)
            U = 1.0 / ratios.sum(axis=2)                   # (N, c)

            # centroid update
            um  = U ** m
            V_new = (um.T @ X_) / um.sum(axis=0)[:, None]

            if np.linalg.norm(V_new - V) < tol:
                V = V_new
                break
            V = V_new

        J = float(np.sum(
            (U ** m) * np.stack(
                [np.sum((X_ - V[j]) ** 2, axis=1) for j in range(c)], axis=1
            )
        ))
        if J < best_J:
            best_J, best_U, best_V = J, U.copy(), V.copy()

    return best_U, best_V, best_J


# ── Uncertainty ───────────────────────────────────────────────────────────────

def fuzzy_entropy(U: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Shannon entropy of membership rows. Shape: (N,)"""
    return -np.sum(U * np.log(U + eps), axis=1)


def epistemic_uncertainty(features_mc: np.ndarray) -> np.ndarray:
    """
    Mean per-dimension variance across MC passes.

    Parameters
    ----------
    features_mc : (T, N, d)

    Returns
    -------
    u_epi : (N,)
    """
    return np.mean(np.var(features_mc, axis=0), axis=1)


def unified_uncertainty(
    u_epi: np.ndarray,
    h_fuzz: np.ndarray,
    beta: float = 0.5,
) -> np.ndarray:
    """Omega_i = beta * norm(u_epi) + (1-beta) * norm(h_fuzz)"""
    def minmax(x):
        lo, hi = x.min(), x.max()
        return (x - lo) / (hi - lo + 1e-12)
    return beta * minmax(u_epi) + (1.0 - beta) * minmax(h_fuzz)


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate_clustering(Z: np.ndarray, labels: np.ndarray) -> dict:
    """Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Score."""
    if len(np.unique(labels)) < 2:
        return {"silhouette": float("nan"), "dbi": float("nan"), "chs": float("nan")}
    return {
        "silhouette": float(silhouette_score(Z, labels)),
        "dbi":        float(davies_bouldin_score(Z, labels)),
        "chs":        float(calinski_harabasz_score(Z, labels)),
    }


def cluster_purity(labels_pred: np.ndarray, labels_true: np.ndarray) -> float:
    """Average per-cluster purity (fraction of majority class)."""
    correct, total = 0, 0
    for c in np.unique(labels_pred):
        mask = labels_pred == c
        counts = np.bincount(labels_true[mask])
        correct += counts.max()
        total   += mask.sum()
    return correct / total if total > 0 else float("nan")


def select_n_clusters(
    Z: np.ndarray,
    c_range=range(2, 9),
    m: float = 2.0,
    n_init: int = 3,
) -> tuple:
    """Select c by silhouette maximisation. Returns (best_c, scores_list)."""
    scores = []
    for c in c_range:
        U, _, _ = fuzzy_cmeans(Z, c=c, m=m, n_init=n_init)
        hard = np.argmax(U, axis=1)
        if len(np.unique(hard)) < 2:
            scores.append(-1.0)
        else:
            scores.append(float(silhouette_score(Z, hard)))
    best_c = list(c_range)[int(np.argmax(scores))]
    return best_c, scores
