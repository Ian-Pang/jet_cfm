#!/bin/bash
# This script is to be run inside an `salloc` shell (e.g., 4 nodes × 4 GPUs)

# Activate environment
source ~/.bashrc
conda activate optimal-jets-gpu

# Go to repo
cd ~/optimal_tagger

# Set master address and port from SLURM
export MASTER_ADDR=$(scontrol show hostname $SLURM_NODELIST | head -n 1)
export MASTER_PORT=29500  # Must match port used in Trainer

# Optional NCCL debug flags
# export NCCL_DEBUG=INFO
# export NCCL_IB_DISABLE=1
# export NCCL_P2P_DISABLE=1

# Launch distributed prediction with srun
srun --mpi=none \
     --ntasks=16 \
     --ntasks-per-node=4 \
     --cpus-per-task=32 \
     --cpu-bind=cores \
     python sample_epic_lightning_cond.py \
        --condition_on_jet_type \
        --jet_type top \
        --model_ckpt /global/homes/i/ipang001/optimal_tagger/results/model_cond_iter2/best-epic-epoch=150-val_loss=3.9983.ckpt \
        --num_samples 10000000 \
        --multiplicity_reference_path /pscratch/sd/i/ipang001/optimal_tagger/data/top_multiplicity_reference.npy \
        --postprocess \
        --stats_path /global/homes/i/ipang001/optimal_tagger/epic_stats.npy \
        --save_path /pscratch/sd/i/ipang001/optimal_tagger/generated_data_cond_iter2/top \
        --mask_path /pscratch/sd/i/ipang001/optimal_tagger/generated_data_cond_iter2/top_masks \
        --overwrite \
        --tag top
