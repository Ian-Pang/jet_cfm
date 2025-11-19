import torch
import numpy as np
import argparse
import os
from pytorch_lightning import LightningModule, Trainer
from pytorch_lightning.utilities.rank_zero import rank_zero_only
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
from src.models import EPiC_Network, EPiC_Network_Conditional
from src.utils import inverse_standardize
from torchdyn.core import NeuralODE
import glob


class DummyJetDataset(Dataset):
    def __init__(self, total_samples, max_constituents, mult_info, jet_type_label=None):
        self.total_samples = total_samples
        self.max_constituents = max_constituents
        self.mults = np.random.choice(
            mult_info['multiplicities'],
            size=total_samples,
            p=mult_info['probabilities']
        )
        self.jet_type_label = jet_type_label

    def __len__(self):
        return self.total_samples

    def __getitem__(self, idx):
        n = self.mults[idx]
        noise = torch.zeros(self.max_constituents, 3)
        mask = torch.zeros(self.max_constituents)
        noise[:n] = torch.randn(n, 3)
        mask[:n] = 1.0

        if self.jet_type_label is not None:
            jet_type = torch.tensor(self.jet_type_label, dtype=torch.long)
            return noise, mask, jet_type
        else:
            return noise, mask



class TorchdynWrapper(torch.nn.Module):
    def __init__(self, model, mask, jet_type=None):
        super().__init__()
        self.model = model
        self.mask = mask
        self.jet_type = jet_type

    def forward(self, t, x, **kwargs):
        t = t.repeat(x.shape[0])[:, None]
        if self.jet_type is not None:
            return self.model(t=t, x=x, mask=self.mask, jet_type=self.jet_type)
        else:
            return self.model(t=t, x=x, mask=self.mask)



def postprocess_epic(samples, stats):
    log_ptrel = inverse_standardize(samples[:, :, 0], stats['ptrel_mean'], stats['ptrel_std'])
    deta = inverse_standardize(samples[:, :, 1], stats['deta_mean'], stats['deta_std'])
    dphi = inverse_standardize(samples[:, :, 2], stats['dphi_mean'], stats['dphi_std'])
    ptrel = 10 ** log_ptrel
    return np.stack([ptrel, deta, dphi], axis=-1)


class EPiCSampler(LightningModule):
    def __init__(self, ckpt_path, save_path, mask_path, postprocess, stats_path=None, overwrite=False,
                 condition_on_jet_type=False):
        super().__init__()

        if condition_on_jet_type:
            model = EPiC_Network_Conditional()
        else:
            model = EPiC_Network()

        checkpoint = torch.load(ckpt_path, map_location="cpu")
        state_dict = checkpoint["state_dict"]
        new_state_dict = {k.replace("model.", ""): v for k, v in state_dict.items() if k.startswith("model.")}
        model.load_state_dict(new_state_dict, strict=True)

        self.model = model.to(self.device).eval()
        self.condition_on_jet_type = condition_on_jet_type

        self.t_span = torch.linspace(0, 1, 300)
        self.save_path = save_path
        self.mask_path = mask_path
        self.postprocess = postprocess
        self.overwrite = overwrite

        self.stats = np.load(stats_path, allow_pickle=True).item() if postprocess else None

    def predict_step(self, batch, batch_idx):
        if self.condition_on_jet_type:
            x, mask, jet_type = batch
            jet_type = jet_type.to(self.device)
        else:
            x, mask = batch
            jet_type = None
        x, mask = x.to(self.device), mask.to(self.device)
        wrapper = TorchdynWrapper(self.model, mask, jet_type)
        neural_ode = NeuralODE(wrapper, solver='euler')
        traj = neural_ode.trajectory(x=x, t_span=self.t_span)

        final_output = traj[-1].cpu()
        mask = mask.cpu()

        rank = dist.get_rank() if dist.is_initialized() else 0
        base = f"_rank{rank}_batch{batch_idx}"
        mask_file = f"{self.mask_path}{base}.npy"
        post_file = f"{self.save_path}_post{base}.npy"

        np.save(mask_file, mask.numpy())
        print(f"[Rank {rank}] Saved mask: {mask_file}")

        if self.postprocess:
            postprocessed = postprocess_epic(final_output.numpy(), self.stats)
            postprocessed *= mask.unsqueeze(-1).numpy()
            np.save(post_file, postprocessed)
            print(f"[Rank {rank}] Saved postprocessed: {post_file}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--condition_on_jet_type', action='store_true')
    parser.add_argument('--jet_type', type=str, choices=['qcd', 'top'], help="Jet type label for conditional model")
    parser.add_argument('--model_ckpt', type=str, required=True)
    parser.add_argument('--num_samples', type=int, default=1200000)
    parser.add_argument('--save_path', type=str, default="samples/sample")
    parser.add_argument('--mask_path', type=str, default="samples/mask")
    parser.add_argument('--postprocess', action='store_true')
    parser.add_argument('--stats_path', type=str)
    parser.add_argument('--multiplicity_reference_path', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=10000)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--tag', type=str, default="sample", help="Prefix for merged output files (e.g., qcd or top)")

    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.mask_path), exist_ok=True)
    if args.postprocess:
        os.makedirs(os.path.dirname(args.save_path), exist_ok=True)

    print("Loading multiplicity info...")
    mult_info = np.load(args.multiplicity_reference_path, allow_pickle=True).item()
    jet_type_map = {'qcd': 0, 'top': 1}
    jet_type_label = jet_type_map[args.jet_type] if args.condition_on_jet_type else None

    dataset = DummyJetDataset(args.num_samples, 40, mult_info, jet_type_label=jet_type_label)


    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    print("Initializing sampler...")
    model = EPiCSampler(
        ckpt_path=args.model_ckpt,
        save_path=args.save_path,
        mask_path=args.mask_path,
        postprocess=args.postprocess,
        stats_path=args.stats_path,
        overwrite=args.overwrite,
        condition_on_jet_type=args.condition_on_jet_type
    )


    from pytorch_lightning.callbacks import TQDMProgressBar
    trainer = Trainer(
        strategy="ddp",
        accelerator="gpu",
        devices=torch.cuda.device_count(),
        num_nodes=int(os.environ.get("SLURM_JOB_NUM_NODES", 1)),
        precision = 32,
        logger=False,
        enable_checkpointing=False,
        callbacks=[TQDMProgressBar(refresh_rate=1)]
    )

    print("Sampling with trainer.predict...")
    trainer.predict(model, dataloaders=dataloader)

    if dist.is_initialized():
        dist.barrier()

    if not dist.is_initialized() or dist.get_rank() == 0:
        def merge_and_cleanup(pattern, output_file):
            files = sorted(glob.glob(pattern))
            if not files:
                print(f"[Rank 0] No files found for pattern: {pattern}")
                return
            print(f"[Rank 0] Merging {len(files)} files → {output_file}...")
            arrays = [np.load(f) for f in files]
            merged = np.concatenate(arrays, axis=0)
            np.save(output_file, merged)
            print(f"[Rank 0] Saved merged array to {output_file} with shape {merged.shape}")
            for f in files:
                os.remove(f)
            print(f"[Rank 0] Deleted {len(files)} individual files")

        mask_pattern = f"{args.mask_path}_rank*_batch*.npy"
        tag = args.tag

        mask_merged = os.path.join(os.path.dirname(args.mask_path), f"{tag}_masks_merged.npy")
        merge_and_cleanup(mask_pattern, mask_merged)

        if args.postprocess:
            post_pattern = f"{args.save_path}_post_rank*_batch*.npy"
            post_merged = os.path.join(os.path.dirname(args.save_path), f"{tag}_post_merged.npy")
            merge_and_cleanup(post_pattern, post_merged)



if __name__ == "__main__":
    main()
