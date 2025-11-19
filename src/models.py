import torch
from tqdm import tqdm
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.weight_norm as weight_norm
import numpy as np
import math
from torchcfm.optimal_transport import OTPlanSampler
from torchdyn.core import NeuralODE
from torch.utils.data import DataLoader

# --- MASKING UTILITIES ---
def create_mask(batch):
    return (batch.abs().sum(dim=-1) > 0).float()

def get_multiplicity_distribution(dataset):
    counts = (dataset[:, :, 0] != 0).sum(axis=1)
    unique, freqs = np.unique(counts, return_counts=True)
    prob = freqs / freqs.sum()
    return unique, prob

# --- TIME EMBEDDING ---
def timestep_sinusoidal_embedding(timesteps, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=timesteps.device) / half)
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding

class EPiC_layer(nn.Module):
    def __init__(self, local_in_dim, hid_dim, latent_dim, context_dim):
        super(EPiC_layer, self).__init__()
        self.fc_global1 = weight_norm(nn.Linear(2 * hid_dim + latent_dim, hid_dim)) 
        self.fc_global2 = weight_norm(nn.Linear(hid_dim, latent_dim)) 
        self.fc_local1 = weight_norm(nn.Linear(local_in_dim + latent_dim + context_dim, hid_dim))
        self.fc_local2 = weight_norm(nn.Linear(hid_dim, hid_dim))

    def forward(self, x_global, x_local, context, mask):
        """
        Args:
            x_global: (batch, latent_dim)
            x_local:  (batch, num_points, hid_dim)
            context:  (batch, num_points, context_dim)
            mask:     (batch, num_points, 1) — float or bool mask
        Returns:
            x_global, x_local: updated latent/global features
        """
        # --- Mask-aware pooling ---
        masked_local = x_local * mask  # (B, N, D)
        sum_pool = masked_local.sum(1)  # (B, D)
        count = mask.sum(1).clamp(min=1e-6)  # (B, 1)
        mean_pool = sum_pool / count  # (B, D)

        # --- Global update ---
        x_pooledCATglobal = torch.cat([mean_pool, sum_pool*0.03, x_global], dim=1)  # (B, 2*D + latent)
        x_global1 = F.leaky_relu(self.fc_global1(x_pooledCATglobal))
        x_global = F.leaky_relu(self.fc_global2(x_global1) + x_global)

        # --- Local update ---
        B, N, _ = x_local.shape
        x_global2local = x_global.unsqueeze(1).expand(-1, N, -1)  # (B, N, latent)
        x_localCATglobal = torch.cat([x_local, x_global2local, context], dim=-1)  # (B, N, D+latent+context)
        x_local1 = F.leaky_relu(self.fc_local1(x_localCATglobal))
        x_local = F.leaky_relu(self.fc_local2(x_local1) + x_local)

        return x_global, x_local


class EPiC_Projection(nn.Module):
    def __init__(self, dim_latent_global, latent_local, dim_hidden):
        super(EPiC_Projection, self).__init__()
        self.local_0 = weight_norm(nn.Linear(latent_local, dim_hidden))
        self.global_0 = weight_norm(nn.Linear(2 * dim_hidden, dim_hidden))
        self.global_1 = weight_norm(nn.Linear(dim_hidden, dim_hidden))
        self.global_2 = weight_norm(nn.Linear(dim_hidden, dim_latent_global))

    def meansum_pooling(self, x_local, mask):
        mask = mask.float()
        masked_x = x_local * mask
        sum_pool = masked_x.sum(1)
        count = mask.sum(1).clamp(min=1e-6)
        mean_pool = sum_pool / count
        return torch.cat([mean_pool, sum_pool*0.03], dim=-1)

    def forward(self, x_local, mask):
        x_local = F.leaky_relu(self.local_0(x_local.float()))
        x_global = self.meansum_pooling(x_local, mask)
        x_global = F.leaky_relu(self.global_0(x_global))
        x_global = F.leaky_relu(self.global_1(x_global))
        x_global = F.leaky_relu(self.global_2(x_global))
        return x_global, x_local

class EPiC_Network(nn.Module):
    def __init__(self, dim_features=3, dim_latent_global=32, time_embedding='sinusoidal', dim_time_embedding=16, dim_hidden=300, num_layers=12, skip_connection=True):
        super(EPiC_Network, self).__init__()
        self.time_embedding = time_embedding
        self.dim_time_embedding = dim_time_embedding
        self.num_layers = num_layers
        self.skip_connection = skip_connection
        self.epic_proj = EPiC_Projection(dim_latent_global, dim_features + dim_time_embedding, dim_hidden)
        self.epic_layers = nn.ModuleList([
            EPiC_layer(local_in_dim=dim_hidden, hid_dim=dim_hidden, latent_dim=dim_latent_global, context_dim=dim_time_embedding)
            for _ in range(num_layers)
        ])
        self.output = weight_norm(nn.Linear(dim_hidden, dim_features))

    def forward(self, t, x, mask=None):
        if mask is None:
            mask = (x.abs().sum(dim=-1) > 0).float()
        mask = mask.unsqueeze(-1)

        # Time embedding
        if t.dim() == 2 and t.shape[1] == 1:
            t = t.squeeze(1)
        t_emb = timestep_sinusoidal_embedding(t, self.dim_time_embedding)
        t_rep = t_emb.unsqueeze(1).expand(-1, x.shape[1], -1)


        x_local = torch.cat([x, t_rep], dim=-1) * mask

        x_global, x_local = self.epic_proj(x_local, mask)

        if self.skip_connection:
            x_global_skip = x_global.clone()
            x_local_skip = x_local.clone()

        # EPiC blocks with proper masked layer call
        for layer in self.epic_layers:
            x_global, x_local = layer(x_global, x_local * mask, t_rep * mask, mask)
            if self.skip_connection:
                x_global += x_global_skip
                x_local = (x_local + x_local_skip) * mask  # ensure masking is reapplied

        return self.output(x_local) * mask

class EPiC_Network_Conditional(nn.Module):
    def __init__(
        self,
        dim_features=3,
        dim_latent_global=32,
        time_embedding='sinusoidal',
        dim_time_embedding=16,
        dim_hidden=300,
        num_layers=12,
        skip_connection=True,
        dim_jet_type_emb=8
    ):
        super(EPiC_Network_Conditional, self).__init__()
        self.time_embedding = time_embedding
        self.dim_time_embedding = dim_time_embedding
        self.num_layers = num_layers
        self.skip_connection = skip_connection
        self.dim_jet_type_emb = dim_jet_type_emb

        self.epic_proj = EPiC_Projection(
            dim_latent_global,
            dim_features + dim_time_embedding + dim_jet_type_emb,
            dim_hidden
        )

        self.epic_layers = nn.ModuleList([
            EPiC_layer(
                local_in_dim=dim_hidden,
                hid_dim=dim_hidden,
                latent_dim=dim_latent_global,
                context_dim=dim_time_embedding + dim_jet_type_emb
            ) for _ in range(num_layers)
        ])

        self.jet_type_embedding = nn.Embedding(2, dim_jet_type_emb)
        self.output = weight_norm(nn.Linear(dim_hidden, dim_features))

    def forward(self, t, x, mask=None, jet_type=None):
        if mask is None:
            mask = (x.abs().sum(dim=-1) > 0).float()
        mask = mask.unsqueeze(-1)

        # Time embedding
        if t.dim() == 2 and t.shape[1] == 1:
            t = t.squeeze(1)
        t_emb = timestep_sinusoidal_embedding(t, self.dim_time_embedding)  # (B, D_t)
        t_rep = t_emb.unsqueeze(1).expand(-1, x.shape[1], -1)  # (B, N, D_t)

        # Jet type embedding
        if jet_type is None:
            raise ValueError("jet_type must be provided for EPiC_Network_Conditional")
        jet_emb = self.jet_type_embedding(jet_type)  # (B, D_j)
        jet_rep = jet_emb.unsqueeze(1).expand(-1, x.shape[1], -1)  # (B, N, D_j)

        context = torch.cat([t_rep, jet_rep], dim=-1)
        x_local = torch.cat([x, context], dim=-1) * mask

        x_global, x_local = self.epic_proj(x_local, mask)

        if self.skip_connection:
            x_global_skip = x_global.clone()
            x_local_skip = x_local.clone()

        for layer in self.epic_layers:
            x_global, x_local = layer(x_global, x_local * mask, context * mask, mask)
            if self.skip_connection:
                x_global += x_global_skip
                x_local = (x_local + x_local_skip) * mask

        return self.output(x_local) * mask
