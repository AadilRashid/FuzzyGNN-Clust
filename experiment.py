"""
experiment.py — Full FuzzyGNN-Clust pipeline.

Usage
-----
# Synthetic data (no datasets needed):
    python experiment.py

# Real data (C-NMC or AML-LMU):
    python experiment.py --data_dir /path/to/images --dataset_name C-NMC

# All options:
    python experiment.py --help
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.neighbors import NearestNeighbors

from models import FeatureExtractor, GATEncoder
from utils import (
    get_dataset,
    fuzzy_cmeans,
    fuzzy_entropy,
    epistemic_uncertainty,
    unified_uncertainty,
    evaluate_clustering,
    cluster_purity,
    select_n_clusters,
)


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="FuzzyGNN-Clust experiment")
    p.add_argument("--data_dir",      type=str,   default=None,
                   help="Root directory of images (C-NMC or AML-LMU). "
                        "Omit to run on synthetic data.")
    p.add_argument("--dataset_name",  type=str,   default="synthetic",
                   help="Name tag for output files.")
    p.add_argument("--out_dir",       type=str,   default="results",
                   help="Directory for saved outputs.")
    p.add_argument("--feat_dim",      type=int,   default=512)
    p.add_argument("--gat_out_dim",   type=int,   default=128)
    p.add_argument("--k",             type=int,   default=10,
                   help="kNN graph neighbourhood size.")
    p.add_argument("--mc_passes",     type=int,   default=20,
                   help="Monte Carlo dropout passes for uncertainty.")
    p.add_argument("--dropout",       type=float, default=0.3)
    p.add_argument("--gat_epochs",    type=int,   default=200)
    p.add_argument("--gat_lr",        type=float, default=1e-3)
    p.add_argument("--gat_wd",        type=float, default=1e-4)
    p.add_argument("--patience",      type=int,   default=20,
                   help="Early stopping patience for GAT training.")
    p.add_argument("--fcm_m",         type=float, default=2.0)
    p.add_argument("--fcm_n_init",    type=int,   default=10)
    p.add_argument("--beta",          type=float, default=0.5,
                   help="Uncertainty weighting: 0=FCM entropy only, 1=MC only.")
    p.add_argument("--flag_pct",      type=float, default=90.0,
                   help="Percentile threshold for ambiguous flagging.")
    p.add_argument("--batch_size",    type=int,   default=64)
    p.add_argument("--n_synthetic",   type=int,   default=600,
                   help="Number of synthetic images when no data_dir given.")
    p.add_argument("--seed",          type=int,   default=42)
    p.add_argument("--device",        type=str,   default="auto",
                   help="'auto', 'cuda', or 'cpu'.")
    return p.parse_args()


# ── Helpers ───────────────────────────────────────────────────────────────────

def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_knn_graph(
    features: np.ndarray,
    k: int,
    device: torch.device,
) -> tuple:
    """
    Symmetric kNN graph from cosine similarity.

    Returns
    -------
    edge_index : (2, E) LongTensor
    edge_weight: (E,)  FloatTensor  (cosine similarity values)
    """
    nbrs = NearestNeighbors(n_neighbors=k + 1, metric='cosine', n_jobs=-1)
    nbrs.fit(features)
    dists, indices = nbrs.kneighbors(features)   # dists = 1 - cosine_sim

    rows, cols, weights = [], [], []
    N = features.shape[0]
    for i in range(N):
        for j_idx in range(1, k + 1):           # skip self (index 0)
            j   = indices[i, j_idx]
            sim = float(1.0 - dists[i, j_idx])  # cosine similarity
            rows.append(i); cols.append(j); weights.append(sim)
            rows.append(j); cols.append(i); weights.append(sim)

    # Deduplicate
    seen = {}
    for r, c, w in zip(rows, cols, weights):
        key = (min(r, c), max(r, c))
        if key not in seen:
            seen[key] = w
    src = [k[0] for k in seen]; dst = [k[1] for k in seen]
    wts = [seen[k] for k in seen]
    # Make symmetric (both directions)
    src_full = src + dst
    dst_full = dst + src
    wts_full = wts + wts

    edge_index  = torch.tensor([src_full, dst_full], dtype=torch.long,  device=device)
    edge_weight = torch.tensor(wts_full,             dtype=torch.float, device=device)
    return edge_index, edge_weight


def train_gat(
    encoder: GATEncoder,
    h0: torch.Tensor,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
    epochs: int,
    lr: float,
    wd: float,
    patience: int,
    device: torch.device,
) -> list:
    """Train GAT with reconstruction loss + early stopping. Returns loss history."""
    encoder.train()
    opt = optim.Adam(encoder.parameters(), lr=lr, weight_decay=wd)

    best_loss, wait, best_state = np.inf, 0, None
    history = []

    for epoch in range(1, epochs + 1):
        opt.zero_grad()
        z    = encoder(h0, edge_index)
        loss = encoder.reconstruction_loss(z, edge_index, edge_weight, lam=wd)
        loss.backward()
        opt.step()

        val = loss.item()
        history.append(val)

        if val < best_loss - 1e-6:
            best_loss  = val
            wait       = 0
            best_state = {k: v.clone() for k, v in encoder.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                print(f"  Early stopping at epoch {epoch} (best loss {best_loss:.6f})")
                break

        if epoch % 20 == 0 or epoch == 1:
            print(f"  Epoch {epoch:>4d}/{epochs}  loss={val:.6f}")

    if best_state is not None:
        encoder.load_state_dict(best_state)
    return history


# ── Stage 1: Feature Extraction ───────────────────────────────────────────────

def stage1_extract(args, dataset, device) -> tuple:
    """
    Returns
    -------
    mean_feats  : (N, feat_dim)  mean features across MC passes
    feats_mc    : (T, N, feat_dim) all MC pass features
    """
    extractor = FeatureExtractor(
        out_dim=args.feat_dim, dropout_rate=args.dropout
    ).to(device)
    extractor.eval()

    loader = DataLoader(
        dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=0, pin_memory=(device.type == 'cuda'),
    )

    print(f"\n[Stage 1] Extracting features ({args.mc_passes} MC passes) ...")
    t0 = time.time()

    all_passes = [[] for _ in range(args.mc_passes)]
    for imgs, _ in loader:
        imgs = imgs.to(device)
        mc   = extractor.extract(imgs, mc_passes=args.mc_passes)  # (T, B, d)
        for t in range(args.mc_passes):
            all_passes[t].append(mc[t].cpu().numpy())

    feats_mc   = np.stack(
        [np.concatenate(all_passes[t], axis=0) for t in range(args.mc_passes)],
        axis=0,
    )  # (T, N, d)
    mean_feats = feats_mc.mean(axis=0)  # (N, d)

    print(f"  Done in {time.time()-t0:.1f}s  |  shape: {mean_feats.shape}")
    return mean_feats, feats_mc


# ── Stage 2: Graph Construction ───────────────────────────────────────────────

def stage2_graph(args, mean_feats, device) -> tuple:
    print(f"\n[Stage 2] Building kNN graph (k={args.k}) ...")
    t0 = time.time()
    edge_index, edge_weight = build_knn_graph(mean_feats, args.k, device)
    print(f"  Edges: {edge_index.shape[1]}  |  {time.time()-t0:.1f}s")
    return edge_index, edge_weight


# ── Stage 3: GAT Embedding ────────────────────────────────────────────────────

def stage3_gat(args, mean_feats, edge_index, edge_weight, device) -> tuple:
    print(f"\n[Stage 3] Training GAT encoder ({args.gat_epochs} epochs max) ...")
    h0 = torch.tensor(mean_feats, dtype=torch.float, device=device)

    encoder = GATEncoder(
        in_dim=args.feat_dim,
        out_dim=args.gat_out_dim,
        dropout=args.dropout,
    ).to(device)

    history = train_gat(
        encoder, h0, edge_index, edge_weight,
        epochs=args.gat_epochs, lr=args.gat_lr, wd=args.gat_wd,
        patience=args.patience, device=device,
    )

    encoder.eval()
    with torch.no_grad():
        z = encoder(h0, edge_index).cpu().numpy()   # (N, gat_out_dim)

    print(f"  GAT embeddings shape: {z.shape}")
    return z, history, encoder


# ── Stage 4: Fuzzy C-Means + Uncertainty ─────────────────────────────────────

def stage4_cluster(args, Z, feats_mc) -> dict:
    print(f"\n[Stage 4] Selecting cluster count and running Fuzzy C-Means ...")
    t0 = time.time()

    best_c, ss_scores = select_n_clusters(
        Z, c_range=range(2, 9), m=args.fcm_m, n_init=3
    )
    print(f"  Cluster selection: c={best_c}  "
          f"(silhouettes: {[f'{s:.3f}' for s in ss_scores]})")

    U, centroids, J_m = fuzzy_cmeans(
        Z, c=best_c, m=args.fcm_m, n_init=args.fcm_n_init, seed=args.seed
    )
    hard_labels = np.argmax(U, axis=1)

    # Uncertainty
    u_epi  = epistemic_uncertainty(feats_mc)
    h_fuzz = fuzzy_entropy(U)
    omega  = unified_uncertainty(u_epi, h_fuzz, beta=args.beta)
    tau    = np.percentile(omega, args.flag_pct)
    flagged = omega > tau

    print(f"  FCM objective J_m = {J_m:.4f}  |  {time.time()-t0:.1f}s")
    print(f"  Flagged {flagged.sum()} / {len(flagged)} samples "
          f"({100*flagged.mean():.1f}%) as ambiguous (tau={tau:.4f})")

    return {
        "best_c":      best_c,
        "U":           U,
        "centroids":   centroids,
        "hard_labels": hard_labels,
        "u_epi":       u_epi,
        "h_fuzz":      h_fuzz,
        "omega":       omega,
        "tau":         tau,
        "flagged":     flagged,
        "J_m":         J_m,
    }


# ── Evaluation & Reporting ────────────────────────────────────────────────────

def report(args, Z, cluster_out, gat_history, out_dir):
    hard   = cluster_out["hard_labels"]
    omega  = cluster_out["omega"]
    flagged = cluster_out["flagged"]

    metrics = evaluate_clustering(Z, hard)
    metrics_unflagged = evaluate_clustering(Z[~flagged], hard[~flagged])

    # Per-cluster stats
    cluster_stats = []
    for c in range(cluster_out["best_c"]):
        mask = hard == c
        cluster_stats.append({
            "cluster":    int(c),
            "size":       int(mask.sum()),
            "pct":        float(100 * mask.mean()),
            "mean_u_max": float(cluster_out["U"][mask].max(axis=1).mean()),
            "mean_omega": float(omega[mask].mean()),
        })

    results = {
        "dataset":          args.dataset_name,
        "n_samples":        int(len(hard)),
        "n_clusters":       int(cluster_out["best_c"]),
        "metrics_full":     metrics,
        "metrics_unflagged": metrics_unflagged,
        "mean_omega":       float(omega.mean()),
        "std_omega":        float(omega.std()),
        "flag_rate_pct":    float(100 * flagged.mean()),
        "tau":              float(cluster_out["tau"]),
        "fcm_J_m":          float(cluster_out["J_m"]),
        "cluster_stats":    cluster_stats,
        "gat_final_loss":   float(gat_history[-1]) if gat_history else None,
    }

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{args.dataset_name}_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 60)
    print(f"  Dataset        : {args.dataset_name}")
    print(f"  N samples      : {results['n_samples']}")
    print(f"  Clusters (c)   : {results['n_clusters']}")
    print(f"  Silhouette     : {metrics['silhouette']:.4f}")
    print(f"  DBI            : {metrics['dbi']:.4f}")
    print(f"  CHS            : {metrics['chs']:.1f}")
    print(f"  Silhouette (unflagged): {metrics_unflagged['silhouette']:.4f}")
    print(f"  Mean Omega     : {results['mean_omega']:.4f} +/- {results['std_omega']:.4f}")
    print(f"  Flag rate      : {results['flag_rate_pct']:.1f}%")
    print(f"\n  Per-cluster stats:")
    for cs in cluster_stats:
        print(f"    Cluster {cs['cluster']}: n={cs['size']} ({cs['pct']:.1f}%)  "
              f"u_max={cs['mean_u_max']:.3f}  Omega={cs['mean_omega']:.4f}")
    print(f"\n  Results saved -> {out_path}")
    print("=" * 60)

    return results


# ── Save artefacts ────────────────────────────────────────────────────────────

def save_artefacts(args, Z, cluster_out, gat_history, out_dir):
    tag = args.dataset_name
    np.save(os.path.join(out_dir, f"{tag}_embeddings.npy"),   Z)
    np.save(os.path.join(out_dir, f"{tag}_memberships.npy"),  cluster_out["U"])
    np.save(os.path.join(out_dir, f"{tag}_hard_labels.npy"),  cluster_out["hard_labels"])
    np.save(os.path.join(out_dir, f"{tag}_omega.npy"),        cluster_out["omega"])
    np.save(os.path.join(out_dir, f"{tag}_gat_loss.npy"),     np.array(gat_history))
    print(f"  Artefacts saved to {out_dir}/")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    set_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"[config] Device: {device}  |  Dataset: {args.dataset_name}")

    os.makedirs(args.out_dir, exist_ok=True)

    # ── Load data
    dataset, is_synthetic = get_dataset(args.data_dir, args.n_synthetic)
    if is_synthetic:
        args.dataset_name = "synthetic"

    # ── Stage 1: Feature extraction + MC dropout
    mean_feats, feats_mc = stage1_extract(args, dataset, device)

    # ── Stage 2: kNN graph
    edge_index, edge_weight = stage2_graph(args, mean_feats, device)

    # ── Stage 3: GAT embedding
    Z, gat_history, encoder = stage3_gat(
        args, mean_feats, edge_index, edge_weight, device
    )

    # ── Stage 4: Fuzzy C-Means + uncertainty
    cluster_out = stage4_cluster(args, Z, feats_mc)

    # ── Evaluate & report
    results = report(args, Z, cluster_out, gat_history, args.out_dir)

    # ── Save artefacts
    save_artefacts(args, Z, cluster_out, gat_history, args.out_dir)

    return results


if __name__ == "__main__":
    main()
