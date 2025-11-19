# EPiC-FM: SURFing to the Fundamental Limit of Jet Tagging

This repository contains training, sampling, and evaluation scripts for working with the EPiC-FM conditional flow-matching model for jet generation and likelihood estimation.

## Overview

- **train_epic_cond.py**  
  Trains an EPiC-FM conditional model.  
  Launched using: **launch_train_epic_cond.sh**

- **sample_epic_lightning_cond.py**  
  Generates jets using a trained EPiC-FM model.  
  Launched using: **launch_sample_epic_cond.sh**

- **compute_logp_lightning_cond_order.py**  
  Computes log-likelihoods for generated jets.  
  Launched using: **launch_logp_epic_cond.sh**

## Usage

Each main workflow (training, sampling, likelihood evaluation) has a corresponding launch script.  
**You must edit the arguments inside the launch scripts** to match your setup (paths, hyperparameters, etc.).
