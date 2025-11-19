#!/bin/bash
# Launch script for log-likelihood evaluation using DDP with a conditional EPiC model

# Activate your environment
source ~/.bashrc
conda activate optimal-jets-gpu

# Navigate to the project directory
cd ~/optimal_tagger

# Set master address and port
export MASTER_ADDR=$(scontrol show hostname $SLURM_NODELIST | head -n 1)
export MASTER_PORT=29501  # Use a different port than training/sampling if needed

# Optional debug settings
# export NCCL_DEBUG=INFO
# export NCCL_IB_DISABLE=1
# export NCCL_P2P_DISABLE=1

srun --mpi=none \
     --ntasks=16 \
     --ntasks-per-node=4 \
     --cpus-per-task=32 \
     --cpu-bind=cores \
     python compute_logp_lightning_cond_order.py \
        --condition_on_jet_type \
        --cond_model_ckpt /global/homes/i/ipang001/optimal_tagger/results/model_cond_big/best-epic-epoch=175-val_loss=4.0426.ckpt \
        --qcd_samples_path /pscratch/sd/i/ipang001/optimal_tagger/epicfm_smeared_morestats/fm_qcd_smearavg_100_post.npy \
        --top_samples_path /pscratch/sd/i/ipang001/optimal_tagger/epicfm_smeared_morestats/fm_top_smearavg_100_post.npy \
        --stats_path /global/homes/i/ipang001/optimal_tagger/epic_stats.npy \
        --save_dir /pscratch/sd/i/ipang001/optimal_tagger/epicfm_smeared_morestats/run14 \
        --num_jets 70000 \
        --batch_size 50
