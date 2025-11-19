# File: src/cfm_utils.py
import torch
import numpy as np

def create_mask(batch):
    return (batch.abs().sum(dim=-1) > 0).float()

def pad_t_like_x(t, x):
    if isinstance(t, (float, int)):
        return t
    return t.reshape(-1, *([1] * (x.dim() - 1)))

def compute_mu_t(x0, x1, t):
    t = pad_t_like_x(t, x0)
    return t * x1 + (1 - t) * x0

def sample_xt(x0, x1, t, epsilon, sigma_t=0):
    mu_t = compute_mu_t(x0, x1, t)
    sigma_t = pad_t_like_x(sigma_t, x0)
    return mu_t + sigma_t * epsilon

def sample_noise_like(x):
    return torch.randn_like(x)

def compute_conditional_flow(x0, x1, t, xt):
    return x1 - x0

def sample_location_and_conditional_flow(x0, x1, t=None):
    if t is None:
        t = torch.rand(x0.shape[0]).type_as(x0)
    eps = sample_noise_like(x0)
    xt = sample_xt(x0, x1, t, eps)
    ut = compute_conditional_flow(x0, x1, t, xt)
    return t, xt, ut

def cfm_loss_noise(model, x1, mask, device, jet_type=None):
    x0 = torch.randn_like(x1).to(device)
    x1 = x1.to(device)
    mask = mask.to(device)

    t, xt, ut = sample_location_and_conditional_flow(x0, x1)
    xt = xt.to(device)
    ut = ut.to(device)

    if jet_type is not None:
        jet_type = jet_type.to(device)
        vt = model(t=t, x=xt, mask=mask, jet_type=jet_type)
    else:
        vt = model(t=t, x=xt, mask=mask)

    mse = (vt - ut).pow(2).sum(dim=-1)  # [B, N]
    loss_per_jet = (mse * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
    loss = loss_per_jet.mean()          # per-jet average
    return loss


