"""The two projection heads, the temperature and the contrastive loss (plan, sections 5 and 6)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Heads(nn.Module):
    def __init__(self, dim_a=320, dim_s=512, hidden=512, out=256, tau=0.07, tau_min=0.01, tau_max=0.5):
        super().__init__()
        self.g_a = nn.Sequential(nn.Linear(dim_a, hidden), nn.GELU(), nn.Linear(hidden, out))
        self.g_s = nn.Sequential(nn.Linear(dim_s, hidden), nn.GELU(), nn.Linear(hidden, out))
        self.log_tau = nn.Parameter(torch.tensor(math.log(tau)))
        self.bounds = (math.log(tau_min), math.log(tau_max))

    def z_a(self, h):
        return F.normalize(self.g_a(h.float()), dim=-1)

    def z_s(self, h):
        return F.normalize(self.g_s(h.float()), dim=-1)

    @torch.no_grad()
    def clamp(self):
        self.log_tau.clamp_(*self.bounds)


def clip_loss(z_s, z_a, z_mut, log_tau):
    """Two-way InfoNCE over the batch. z_mut (B, K, D): vectors of the K mutants of each row's own sequence; they are extra
    wrong answers only for the direction "SMILES looks for its sequence". -> loss, dict of detached parts"""
    scale = torch.exp(-log_tau)
    sim = scale * z_s @ z_a.T
    target = torch.arange(len(sim), device=sim.device)
    full = sim if z_mut is None else torch.cat([sim, scale * torch.einsum("bd,bkd->bk", z_s, z_mut)], 1)
    s2a, a2s = F.cross_entropy(full, target), F.cross_entropy(sim.T, target)
    with torch.no_grad():
        parts = {"loss_s2a": s2a.detach(), "loss_a2s": a2s.detach(), "acc_s2a": (sim.argmax(1) == target).float().mean(),
                 "acc_a2s": (sim.argmax(0) == target).float().mean(), "acc_s2a_with_mutants": (full.argmax(1) == target).float().mean()}
    return (s2a + a2s) / 2, parts
