import os
import numpy as np
import argparse
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset
import pytorch_lightning as pl
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import CometLogger
from lightning.pytorch import seed_everything
from src.models import EPiC_Network_Conditional
from src.cfm_utils import cfm_loss_noise
from src.utils import change_coord_const, change_coord_jet, get_multiplicity_distribution, preprocess


class LazyJetDataset(Dataset):
    def __init__(self, npz_path, indices, jet_type_label):
        super().__init__()
        self.data = np.load(npz_path)
        self.ptrel = self.data['ptrel']
        self.deta = self.data['deta']
        self.dphi = self.data['dphi']
        self.mask = self.data['mask']
        self.indices = indices
        self.jet_type_label = jet_type_label  # 0 = QCD, 1 = Top

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        i = self.indices[idx]
        x = np.stack([self.ptrel[i], self.deta[i], self.dphi[i]], axis=-1)
        m = self.mask[i]

        x = torch.tensor(x, dtype=torch.float32)
        m = torch.tensor(m, dtype=torch.float32)
        jet_type = torch.tensor(self.jet_type_label, dtype=torch.long)

        return x, m, jet_type

class FirstAndEvery10EpochsCheckpoint(ModelCheckpoint):
    def on_train_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch
        if epoch % 10 == 0:
            super().on_train_epoch_end(trainer, pl_module)

class JetDataModule(pl.LightningDataModule):
    def __init__(self, batch_size, condition_on_jet_type=False, train_jet_type='all'):
        super().__init__()
        self.batch_size = batch_size
        self.condition_on_jet_type = condition_on_jet_type
        self.train_jet_type = train_jet_type
        self.qcd_path = "/pscratch/sd/i/ipang001/optimal_tagger/iteration_2_data/qcd_post_merged_preprocessed.npz" #"/pscratch/sd/i/ipang001/optimal_tagger/data/preprocessed_qcd.npz"
        self.top_path = "/pscratch/sd/i/ipang001/optimal_tagger/iteration_2_data/top_post_merged_preprocessed.npz" #"/pscratch/sd/i/ipang001/optimal_tagger/data/preprocessed_top.npz"

    def setup(self, stage=None):
        datasets = []

        if self.train_jet_type in ['all', 'qcd']:
            qcd_data = np.load(self.qcd_path)
            qcd_indices = np.arange(len(qcd_data['ptrel']))
            np.random.shuffle(qcd_indices)
            split_qcd = int(0.8 * len(qcd_indices))
            train_qcd = LazyJetDataset(self.qcd_path, qcd_indices[:split_qcd], 0)
            val_qcd = LazyJetDataset(self.qcd_path, qcd_indices[split_qcd:], 0)
            datasets.append(('train', train_qcd))
            datasets.append(('val', val_qcd))

        if self.train_jet_type in ['all', 'top']:
            top_data = np.load(self.top_path)
            top_indices = np.arange(len(top_data['ptrel']))
            np.random.shuffle(top_indices)
            split_top = int(0.8 * len(top_indices))
            train_top = LazyJetDataset(self.top_path, top_indices[:split_top], 1)
            val_top = LazyJetDataset(self.top_path, top_indices[split_top:], 1)
            datasets.append(('train', train_top))
            datasets.append(('val', val_top))

        # Separate train and val datasets and concatenate if needed
        train_datasets = [d for mode, d in datasets if mode == 'train']
        val_datasets = [d for mode, d in datasets if mode == 'val']

        if len(train_datasets) > 1:
            self.train_data = ConcatDataset(train_datasets)
        elif len(train_datasets) == 1:
            self.train_data = train_datasets[0]
        else:
            raise ValueError(f"No training data loaded for train_jet_type={self.train_jet_type}")

        if len(val_datasets) > 1:
            self.val_data = ConcatDataset(val_datasets)
        elif len(val_datasets) == 1:
            self.val_data = val_datasets[0]
        else:
            raise ValueError(f"No validation data loaded for train_jet_type={self.train_jet_type}")


    def train_dataloader(self):
        return DataLoader(self.train_data, batch_size=self.batch_size, shuffle=True, num_workers=4, pin_memory=True)

    def val_dataloader(self):
        return DataLoader(self.val_data, batch_size=self.batch_size, shuffle=False, num_workers=4, pin_memory=True)


class EPiCTrainer(pl.LightningModule):
    def __init__(self, lr=1e-4, condition_on_jet_type=False):
        super().__init__()
        self.condition_on_jet_type = condition_on_jet_type
        if self.condition_on_jet_type:
            self.model = EPiC_Network_Conditional()
        else:
            self.model = EPiC_Network()
        self.lr = lr

    def training_step(self, batch, batch_idx):
        if self.condition_on_jet_type:
            x, mask, jet_type = batch
            # You can later pass jet_type to the model here
        else:
            x, mask, _ = batch
        loss = cfm_loss_noise(self.model, x, mask, self.device, jet_type=jet_type if self.condition_on_jet_type else None)
        self.log("train_loss", loss, prog_bar=True, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        if self.condition_on_jet_type:
            x, mask, jet_type = batch
        else:
            x, mask, _ = batch
        loss = cfm_loss_noise(self.model, x, mask, self.device, jet_type=jet_type if self.condition_on_jet_type else None)
        self.log("val_loss", loss, on_epoch=True, prog_bar=True, sync_dist=True)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "monitor": "val_loss"}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--condition_on_jet_type', action='store_true')
    parser.add_argument('--num_epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=2048)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--save_path', type=str, default='results/lightning')
    parser.add_argument('--resume_from', type=str, default=None, help="Path to checkpoint to resume training from")
    parser.add_argument('--comet_project', type=str, default=None, help="Optional: name of the Comet project")
    parser.add_argument('--comet_workspace', type=str, default=None, help="Optional: Comet workspace")
    parser.add_argument('--comet_api_key', type=str, default=None, help="Optional: Comet API key")
    parser.add_argument('--train_jet_type', type=str, default='all',
                    choices=['all', 'qcd', 'top'],
                    help="Train on 'all' (default), 'qcd' only, or 'top' only jets")
    parser.add_argument('--finetune', action='store_true', help="Load checkpoint weights and fine-tune instead of resuming full training state")


    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.set_float32_matmul_precision('high')

    datamodule = JetDataModule(batch_size=args.batch_size,
                           condition_on_jet_type=args.condition_on_jet_type,
                           train_jet_type=args.train_jet_type)

    model = EPiCTrainer(lr=args.lr, condition_on_jet_type=args.condition_on_jet_type)

    if args.finetune and args.resume_from is not None:
        checkpoint = torch.load(args.resume_from, map_location='cpu')
        # Load state dict, ignoring optimizer etc.
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        print(f"Loaded weights from {args.resume_from} for fine-tuning.")
    # Save best model based on val_loss
    best_checkpoint_callback = ModelCheckpoint(
        dirpath=args.save_path,
        filename='best-epic-{epoch:02d}-{val_loss:.4f}',
        monitor='val_loss',
        mode='min',
        save_top_k=1,
        save_last=False,
    )

    # Save every 10 epochs
    periodic_checkpoint_callback = FirstAndEvery10EpochsCheckpoint(
        dirpath=args.save_path,
        filename='epic-every10-{epoch:02d}',
        save_top_k=-1,
        save_last=False,
    )


    early_stop_callback = EarlyStopping(
        monitor="val_loss",
        min_delta=1e-5,
        patience=50,
        verbose=True,
        mode="min"
    )

    logger = None
    if args.comet_api_key and args.comet_project and args.comet_workspace:
        logger = CometLogger(
            api_key=args.comet_api_key,
            project_name=args.comet_project,
            workspace=args.comet_workspace,
            save_dir=args.save_path
        )

    use_cuda = torch.cuda.is_available()
    trainer_kwargs = dict(
        max_epochs=args.num_epochs,
        accelerator="gpu" if use_cuda else "cpu",
        devices=torch.cuda.device_count() if use_cuda else 1,
        num_nodes=int(os.environ.get("SLURM_JOB_NUM_NODES", 1)),
        precision=32,
        default_root_dir=args.save_path,
        log_every_n_steps=50,
        enable_checkpointing=True,
        callbacks=[best_checkpoint_callback, periodic_checkpoint_callback, early_stop_callback],
        logger=logger,
    )

    # Only resume full training state if NOT fine-tuning
    if args.resume_from is not None and not args.finetune:
        trainer_kwargs["resume_from_checkpoint"] = args.resume_from


    if use_cuda and torch.cuda.device_count() > 1:
        trainer_kwargs["strategy"] = "ddp"


    trainer = Trainer(**trainer_kwargs)
    trainer.fit(model, datamodule=datamodule)


if __name__ == '__main__':
    main()
