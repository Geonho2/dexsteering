"""g_phi grounding MLP probe.

s_phi(p, y | PC) = sigmoid(<g_phi(f(p)), e_CLIP(y)> / tau)

f(p) is a frozen, cached per-point PartField feature (448d, see
docs/documents/partfield-probe-recon.md). e_CLIP(y) is a frozen CLIP text
embedding (see clip_text.py). g_phi (this module) and tau are the only
trainable parameters.

Design: both g_phi(f(p)) and e_CLIP(y) are L2-normalized before the dot
product, and tau is a learnable temperature parameterized in log-space
(SigLIP-style pairwise sigmoid rather than a softmax over a fixed class set,
since s_phi is meant to be queried per (point, text) pair at inference time
against an open part-name vocabulary).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

PARTFIELD_FEAT_DIM = 448
CLIP_EMBED_DIM = 512


class GroundingMLP(nn.Module):
    def __init__(
        self,
        in_dim: int = PARTFIELD_FEAT_DIM,
        hidden_dim: int = 512,
        out_dim: int = CLIP_EMBED_DIM,
        init_tau: float = 0.07,
        min_tau: float = 0.01,
        max_tau: float = 1.0,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )
        self.log_tau = nn.Parameter(torch.log(torch.tensor(float(init_tau))))
        self.min_tau = min_tau
        self.max_tau = max_tau

    @property
    def tau(self) -> torch.Tensor:
        return self.log_tau.exp().clamp(self.min_tau, self.max_tau)

    def forward(self, point_feat: torch.Tensor) -> torch.Tensor:
        """point_feat: [..., 448] -> L2-normalized [..., 512] embedding."""
        g = self.net(point_feat)
        return F.normalize(g, dim=-1)

    def score_logits(
        self, point_feat: torch.Tensor, text_emb: torch.Tensor, tau_override: torch.Tensor | float | None = None
    ) -> torch.Tensor:
        """Pre-sigmoid logits <g_phi(f(p)), e_CLIP(y)> / tau.

        text_emb must already be L2-normalized (see clip_text.precompute_text_embeddings).
        tau_override lets calibration (post-hoc temperature scaling) substitute
        tau_calib without touching the trained tau.
        """
        g = self.forward(point_feat)
        tau = self.tau if tau_override is None else tau_override
        return (g * text_emb).sum(dim=-1) / tau

    def score(self, point_feat: torch.Tensor, text_emb: torch.Tensor, tau_override=None) -> torch.Tensor:
        return torch.sigmoid(self.score_logits(point_feat, text_emb, tau_override))
