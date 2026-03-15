"""
models.py — FeatureExtractor and GATEncoder for FuzzyGNN-Clust.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# ── Feature Extractor ─────────────────────────────────────────────────────────

class FeatureExtractor(nn.Module):
    """
    ResNet50 backbone (frozen) + trainable projection head + MC Dropout.

    Forward returns L2-normalised 512-D feature vectors.
    Call with mc_passes > 1 to get stochastic samples for uncertainty.
    """

    def __init__(self, out_dim: int = 512, dropout_rate: float = 0.3):
        super().__init__()
        backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        # Remove final FC; keep everything up to global average pool
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        for p in self.backbone.parameters():
            p.requires_grad = False

        self.proj = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(2048, out_dim),
        )
        self.dropout_rate = dropout_rate

    def _enable_dropout(self):
        """Switch Dropout layers to train mode so they fire at inference."""
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.train()

    @torch.no_grad()
    def extract(self, x: torch.Tensor, mc_passes: int = 1) -> torch.Tensor:
        x = x.float()
        """
        Parameters
        ----------
        x         : (B, 3, 224, 224)
        mc_passes : T stochastic passes; returns (T, B, out_dim) if T>1,
                    else (B, out_dim)

        Returns
        -------
        features  : L2-normalised
        """
        gap = self.backbone(x).flatten(1)   # (B, 2048)

        if mc_passes == 1:
            self.eval()
            f = F.normalize(self.proj(gap), dim=1)
            return f

        self._enable_dropout()
        passes = []
        for _ in range(mc_passes):
            f = F.normalize(self.proj(gap), dim=1)
            passes.append(f)
        return torch.stack(passes, dim=0)   # (T, B, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gap = self.backbone(x).flatten(1)
        return F.normalize(self.proj(gap), dim=1)


# ── GAT Layer ─────────────────────────────────────────────────────────────────

class GATLayer(nn.Module):
    """
    Single Graph Attention layer (Velickovic et al., ICLR 2018).

    Parameters
    ----------
    in_dim   : input feature dimension
    out_dim  : output dimension per head
    n_heads  : number of attention heads
    concat   : if True, concatenate heads (output = out_dim * n_heads);
               if False, average heads (output = out_dim)
    dropout  : dropout on attention coefficients
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        n_heads: int = 8,
        concat: bool = True,
        dropout: float = 0.3,
        activation=F.elu,
    ):
        super().__init__()
        self.n_heads  = n_heads
        self.out_dim  = out_dim
        self.concat   = concat
        self.act      = activation
        self.dropout  = nn.Dropout(dropout)

        self.W  = nn.Linear(in_dim, out_dim * n_heads, bias=False)
        self.a  = nn.Parameter(torch.empty(1, n_heads, 2 * out_dim))
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        h          : (N, in_dim)
        edge_index : (2, E) — source / target node indices

        Returns
        -------
        h_out : (N, out_dim * n_heads) if concat else (N, out_dim)
        """
        N = h.size(0)
        Wh = self.W(h).view(N, self.n_heads, self.out_dim)  # (N, H, d')

        src, dst = edge_index[0], edge_index[1]
        Wh_src = Wh[src]   # (E, H, d')
        Wh_dst = Wh[dst]   # (E, H, d')

        # Attention logits: a^T [Wh_i || Wh_j]
        e = (self.a * torch.cat([Wh_src, Wh_dst], dim=-1)).sum(-1)  # (E, H)
        e = F.leaky_relu(e, negative_slope=0.2)

        # Softmax per target node per head
        alpha = torch.zeros(N, N, self.n_heads, device=h.device)
        alpha[src, dst] = e
        alpha = torch.softmax(alpha, dim=1)                          # (N, N, H)
        alpha = self.dropout(alpha)

        # Aggregate
        # h_out[i] = sum_j alpha[i,j] * Wh[j]
        h_out = torch.einsum('ijh,jhd->ihd', alpha, Wh)             # (N, H, d')

        if self.concat:
            h_out = self.act(h_out.reshape(N, self.n_heads * self.out_dim))
        else:
            h_out = self.act(h_out.mean(dim=1))                      # (N, d')

        return h_out


# ── GAT Encoder ───────────────────────────────────────────────────────────────

class GATEncoder(nn.Module):
    """
    Two-layer GAT encoder trained with a self-supervised graph reconstruction
    objective (Eq. 8 in the paper).

    Architecture
    ------------
    Layer 1 : in_dim  → 64 per head × 8 heads  → 512  (concat, ELU)
    Layer 2 : 512     → 128                     (single head, ELU)
    """

    def __init__(
        self,
        in_dim: int = 512,
        hidden_per_head: int = 64,
        n_heads_l1: int = 8,
        out_dim: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.gat1 = GATLayer(
            in_dim, hidden_per_head, n_heads=n_heads_l1,
            concat=True, dropout=dropout,
        )
        self.bn1  = nn.BatchNorm1d(hidden_per_head * n_heads_l1)
        self.gat2 = GATLayer(
            hidden_per_head * n_heads_l1, out_dim, n_heads=1,
            concat=False, dropout=dropout,
        )
        self.bn2  = nn.BatchNorm1d(out_dim)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.bn1(self.gat1(h, edge_index))
        h = self.bn2(self.gat2(h, edge_index))
        return h

    def reconstruction_loss(
        self,
        z: torch.Tensor,
        edge_index: torch.Tensor,
        A_weights: torch.Tensor,
        lam: float = 1e-4,
    ) -> torch.Tensor:
        """
        L_recon = mean over edges of (A_ij - sigma(z_i . z_j))^2
        + lambda * Frobenius norm of all weight matrices
        """
        src, dst = edge_index[0], edge_index[1]
        dot = (z[src] * z[dst]).sum(dim=1)
        pred = torch.sigmoid(dot)
        recon = F.mse_loss(pred, A_weights)

        reg = sum(p.pow(2).sum() for p in self.parameters())
        return recon + lam * reg
