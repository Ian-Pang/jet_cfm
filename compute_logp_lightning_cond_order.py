import os
import argparse
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pytorch_lightning import LightningModule, Trainer
from pytorch_lightning.callbacks import TQDMProgressBar
from torchdyn.core import NeuralODE
from torch.distributions import Normal
from torch.func import vmap, jacrev
import torch.distributed as dist
from src.models import EPiC_Network, EPiC_Network_Conditional


class JetDatasetFromNpy(Dataset):
    def __init__(self, npy_path, stats_path, max_jets=100000, jet_type=None):
        mask_path = npy_path.replace("post", "masks")
        # data = np.load(npy_path)[:max_jets]
        # mask = np.load(mask_path)[:max_jets]
        i = 14
        data = np.load(npy_path)[i*max_jets:]
        mask = np.load(mask_path)[i*max_jets:]
        stats = np.load(stats_path, allow_pickle=True).item()

        log_ptrel = np.log10(data[:, :, 0])
        log_ptrel = np.nan_to_num(log_ptrel, nan=0.0, posinf=0.0, neginf=0.0)
        log_ptrel = (log_ptrel - stats['ptrel_mean']) / stats['ptrel_std']
        deta = (data[:, :, 1] - stats['deta_mean']) / stats['deta_std']
        dphi = (data[:, :, 2] - stats['dphi_mean']) / stats['dphi_std']

        preprocessed = np.stack([log_ptrel, deta, dphi], axis=-1).astype(np.float32)
        preprocessed = preprocessed * mask[..., np.newaxis]

        self.data = preprocessed
        self.masks = mask.astype(np.bool_)
        self.jet_type = jet_type

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = torch.tensor(self.data[idx])
        m = torch.tensor(self.masks[idx])
        # Include the original index to preserve order
        if self.jet_type is not None:
            jt = torch.tensor(self.jet_type, dtype=torch.long)
            return x, m, jt, idx
        return x, m, idx


def log_normal(x, mu=0.0, sigma=1.0):
    return Normal(mu, sigma).log_prob(x)


def log_prob_euler(model, x, mask, jet_type=None, start=1.0, end=0.0, number_steps=300):
    with torch.enable_grad():
        time_array = torch.linspace(start, end, number_steps, device=x.device)
        h = time_array[1] - time_array[0]
        z = x.clone().detach()
        int_div = torch.zeros(len(x), device=x.device)

        for i in range(len(time_array) - 1):
            t = time_array[i + 1]
            z = z.detach().requires_grad_()
            t_array = torch.ones(z.shape[0], 1, device=z.device) * t

            if jet_type is not None:
                vt = model(t=t_array, x=z, mask=mask, jet_type=jet_type)
            else:
                vt = model(t=t_array, x=z, mask=mask)

            if jet_type is not None:
                def model_wrt_z(z_, t_, m_, jet_type_):
                    return model(t=t_.unsqueeze(0), x=z_.unsqueeze(0), mask=m_.unsqueeze(0), jet_type=jet_type_.unsqueeze(0)).squeeze(0)
                J = vmap(jacrev(model_wrt_z, argnums=0), in_dims=(0, 0, 0, 0))(z, t_array, mask, jet_type)
            else:
                def model_wrt_z(z_, t_, m_):
                    return model(t=t_.unsqueeze(0), x=z_.unsqueeze(0), mask=m_.unsqueeze(0)).squeeze(0)
                J = vmap(jacrev(model_wrt_z, argnums=0), in_dims=(0, 0, 0))(z, t_array, mask)

            B, N, F = z.shape
            J = J.reshape(B, N * F, N * F)
            diags = torch.diagonal(J, dim1=-1, dim2=-2).reshape(B, N, F)
            trace = (diags * mask.unsqueeze(-1)).sum(dim=(1, 2)).detach()

            z = z + h * vt
            int_div += trace * h

        z_flat = z.view(B * N * F)
        mask_expanded = mask.unsqueeze(-1).expand(-1, -1, F)
        mask_flat = mask_expanded.reshape(B * N * F)
        log_z = (log_normal(z_flat) * mask_flat).reshape(B, N * F).sum(dim=1)

        return (log_z + int_div).detach().cpu().numpy()


class LogProbModule(LightningModule):
    def __init__(self, model_path, temp_dir, tag, condition_on_jet_type=False, jet_type_label=None):
        super().__init__()

        if condition_on_jet_type:
            model = EPiC_Network_Conditional()
        else:
            model = EPiC_Network()

        checkpoint = torch.load(model_path, map_location="cpu")
        state_dict = checkpoint["state_dict"]
        new_state_dict = {k.replace("model.", ""): v for k, v in state_dict.items() if k.startswith("model.")}
        model.load_state_dict(new_state_dict, strict=True)

        self.model = model.eval()

        for param in self.model.parameters():
            param.requires_grad_(True)

        self.temp_dir = temp_dir
        self.tag = tag
        self.jet_type_label = jet_type_label

        os.makedirs(self.temp_dir, exist_ok=True)

    def test_step(self, batch, batch_idx):
        with torch.enable_grad():
            if self.jet_type_label is not None:
                x, mask, _, indices = batch  # Extract indices
                jet_type = torch.full((x.size(0),), self.jet_type_label, dtype=torch.long, device=self.device)
            else:
                x, mask, indices = batch  # Extract indices
                jet_type = None

            x, mask = x.to(self.device), mask.to(self.device)

            logp = log_prob_euler(self.model, x, mask, jet_type=jet_type)

        jet_N = mask.sum(dim=1).cpu().numpy()
        jet_x = x.cpu().numpy()
        indices = indices.cpu().numpy()  # Convert indices to numpy

        rank = self.global_rank if hasattr(self, 'global_rank') else 0
        world_size = self.trainer.world_size if self.trainer else 1
        global_batch_idx = batch_idx * world_size + rank

        # Save indices along with the data
        logp_fname = os.path.join(self.temp_dir, f"logp_{self.tag}_rank{rank}_batch{global_batch_idx}.npy")
        N_fname = os.path.join(self.temp_dir, f"jetN_{self.tag}_rank{rank}_batch{global_batch_idx}.npy")
        x_fname = os.path.join(self.temp_dir, f"jetx_{self.tag}_rank{rank}_batch{global_batch_idx}.npy")
        idx_fname = os.path.join(self.temp_dir, f"indices_{self.tag}_rank{rank}_batch{global_batch_idx}.npy")

        np.save(logp_fname, logp)
        np.save(N_fname, jet_N)
        np.save(x_fname, jet_x)
        np.save(idx_fname, indices)
        
        print(f"[Rank {rank}] Saved logp: {logp_fname}")
        print(f"[Rank {rank}] Saved jet_N: {N_fname}")
        print(f"[Rank {rank}] Saved jet_x: {x_fname}")
        print(f"[Rank {rank}] Saved indices: {idx_fname}")
        
        return None


def merge_and_save(tag, temp_dir, out_path):
    logp_files = sorted([os.path.join(temp_dir, f) for f in os.listdir(temp_dir) if f.startswith(f"logp_{tag}_rank")])
    jetN_files = sorted([os.path.join(temp_dir, f) for f in os.listdir(temp_dir) if f.startswith(f"jetN_{tag}_rank")])
    jetx_files = sorted([os.path.join(temp_dir, f) for f in os.listdir(temp_dir) if f.startswith(f"jetx_{tag}_rank")])
    idx_files = sorted([os.path.join(temp_dir, f) for f in os.listdir(temp_dir) if f.startswith(f"indices_{tag}_rank")])

    if not logp_files or not jetN_files or not idx_files:
        print(f"[Rank 0] No files found for tag {tag}")
        return

    # Load all data with indices
    all_logp = []
    all_jetN = []
    all_jetx = []
    all_indices = []
    
    for logp_f, jetN_f, jetx_f, idx_f in zip(logp_files, jetN_files, jetx_files, idx_files):
        all_logp.append(np.load(logp_f))
        all_jetN.append(np.load(jetN_f))
        all_jetx.append(np.load(jetx_f))
        all_indices.append(np.load(idx_f))
    
    # Concatenate all arrays
    logp = np.concatenate(all_logp, axis=0)
    jet_N = np.concatenate(all_jetN, axis=0)
    jet_x = np.concatenate(all_jetx, axis=0)
    indices = np.concatenate(all_indices, axis=0)
    
    # Sort by original indices to restore order
    sort_order = np.argsort(indices)
    logp = logp[sort_order]
    jet_N = jet_N[sort_order]
    jet_x = jet_x[sort_order]
    
    # Save the ordered results
    logp_out = os.path.join(out_path, f"logp_{tag}.npy")
    np.save(logp_out, logp)
    print(f"[Rank 0] Saved ordered logp: {logp_out}")

    jetN_out = os.path.join(out_path, f"jetN_{tag}.npy")
    np.save(jetN_out, jet_N)
    print(f"[Rank 0] Saved ordered jet_N: {jetN_out}")

    jetx_out = os.path.join(out_path, f"jetx_{tag}.npy")
    np.save(jetx_out, jet_x)
    print(f"[Rank 0] Saved ordered jet_x: {jetx_out}")

    # Clean up temporary files
    for f in logp_files + jetN_files + jetx_files + idx_files:
        try:
            os.remove(f)
        except FileNotFoundError:
            pass
    try:
        os.rmdir(temp_dir)
    except OSError:
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cond_model_ckpt', type=str, required=True)
    parser.add_argument('--qcd_samples_path', type=str, required=True)
    parser.add_argument('--top_samples_path', type=str, required=True)
    parser.add_argument('--stats_path', type=str, required=True)
    parser.add_argument('--save_dir', type=str, required=True)
    parser.add_argument('--num_jets', type=int, default=10000)
    parser.add_argument('--batch_size', type=int, default=200)
    parser.add_argument('--condition_on_jet_type', action='store_true')
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    # jet_type_map = {'qcd': 0}
    # samples = {
    #     'qcd': args.qcd_samples_path
    # }

    # jet_type_map = {'top': 1}
    # samples = {
    #     'top': args.top_samples_path
    # }
    jet_type_map = {'qcd': 0, 'top': 1}
    samples = {
        'qcd': args.qcd_samples_path,
        'top': args.top_samples_path
    }
    for sample_type, sample_path in samples.items():
        for cond_type, cond_label in jet_type_map.items():
            tag = f"{cond_type}model_on_{sample_type}jets"
            print(f"\n🔁 Running: {tag}")
            temp_dir = os.path.join(args.save_dir, f"temp_logp_{tag}")

            dataset = JetDatasetFromNpy(
                npy_path=sample_path,
                stats_path=args.stats_path,
                max_jets=args.num_jets,
                jet_type=cond_label if args.condition_on_jet_type else None
            )

            # Use shuffle=False to maintain order within each rank
            dataloader = DataLoader(
                dataset,
                batch_size=args.batch_size,
                shuffle=False,  # Critical: keep this False
                num_workers=4,
                pin_memory=True
            )

            model = LogProbModule(
                model_path=args.cond_model_ckpt,
                temp_dir=temp_dir,
                tag=tag,
                condition_on_jet_type=args.condition_on_jet_type,
                jet_type_label=cond_label
            )

            trainer = Trainer(
                strategy="ddp",
                accelerator="gpu",
                devices=torch.cuda.device_count(),
                num_nodes=int(os.environ.get("SLURM_JOB_NUM_NODES", 1)),
                precision=32,
                logger=False,
                enable_checkpointing=False,
                inference_mode=False,
                callbacks=[TQDMProgressBar(refresh_rate=1)],
                enable_progress_bar=True,
                enable_model_summary=False
            )

            trainer.test(model, dataloaders=dataloader)

            if trainer.world_size > 1:
                trainer.strategy.barrier()

            if trainer.global_rank == 0:
                merge_and_save(tag, temp_dir, args.save_dir)

            if trainer.world_size > 1:
                trainer.strategy.barrier()

    if not hasattr(main, '_trainer') or main._trainer.global_rank == 0:
        print("[Rank 0] ✅ Finished computing all log-likelihood combinations.")


if __name__ == "__main__":
    main()