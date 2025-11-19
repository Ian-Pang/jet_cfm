#!/bin/bash
# This script is to be run inside an `salloc` shell (e.g., 4 nodes × 4 GPUs)
# Activate environment
source ~/.bashrc
conda activate optimal-jets-gpu

# Go to repo
cd ~/optimal_tagger

# Set master address and port from SLURM
export MASTER_ADDR=$(scontrol show hostname $SLURM_NODELIST | head -n 1)
export MASTER_PORT=29500  # Safe default port

# Optional NCCL debug flags (recommended if debugging comm issues)
# export NCCL_DEBUG=INFO
# export NCCL_IB_DISABLE=1
# export NCCL_P2P_DISABLE=1

# Define variables to easily switch fine-tuning and jet type
FINETUNE_FLAG="" #"--finetune"              # Add this if fine-tuning, leave empty "" if not
RESUME_CHECKPOINT="" #"/global/homes/i/ipang001/optimal_tagger/results/model_cond_big/best-epic-epoch=175-val_loss=4.0426.ckpt"  # Replace with your checkpoint path if fine-tuning
TRAIN_JET_TYPE="all"                    # Options: qcd, top, all

srun --mpi=none \
     --ntasks=16 \
     --ntasks-per-node=4 \
     --cpus-per-task=32 \
     --cpu-bind=cores \
     python train_epic_cond.py \
        --condition_on_jet_type \
        --save_path results/model_cond_iter2 \
        --num_epochs 1000 \
        --batch_size 2048 \
        --train_jet_type ${TRAIN_JET_TYPE} \
        ${FINETUNE_FLAG} \

