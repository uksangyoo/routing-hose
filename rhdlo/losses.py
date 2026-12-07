"""Training losses."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def pred_step_loss(pred, post, node_mask, huber_delta):
    """One-step prediction loss: Huber (huber_delta > 0) or MSE, averaged over valid node
    coordinates when a node mask is given."""
    if huber_delta > 0:
        err = F.huber_loss(pred, post, delta=huber_delta, reduction='none')
    else:
        err = (pred-post)**2
    if node_mask is None:
        return err.mean()
    w = node_mask.unsqueeze(-1)
    return (err*w).sum()/(w.sum()*err.shape[-1]).clamp(min=1.0)


def info_nce(za, zb, material, tau):
    """Symmetric InfoNCE between two context views; same-material worlds are not negatives."""
    a, b = F.normalize(za, dim=-1), F.normalize(zb, dim=-1)
    logits = a@b.T/tau
    same = material[:, None] == material[None, :]
    eye = torch.eye(len(a), dtype=torch.bool, device=a.device)
    logits = logits.masked_fill(same & ~eye, -1e4)
    target = torch.arange(len(a), device=a.device)
    return .5*(F.cross_entropy(logits, target)+F.cross_entropy(logits.T, target))
