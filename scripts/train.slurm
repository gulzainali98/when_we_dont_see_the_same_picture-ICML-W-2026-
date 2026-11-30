#!/bin/bash
# Minimal SLURM job for training the speaker agent (CLEVR or CUB).
#
# Usage (from the repository root):
#   mkdir -p logs
#   sbatch scripts/train.slurm <METHOD> <DATA_ROOT>
#   e.g. sbatch scripts/train.slurm grpo /path/to/CLEVR_v1.0/
#        sbatch scripts/train.slurm kto  /path/to/CUB/
#
# Replace every <PLACEHOLDER> below with values for your cluster.

#SBATCH --job-name=interactive_agents
#SBATCH --partition=<PARTITION>
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:<NUM_GPUS>
#SBATCH --cpus-per-task=<NUM_CPUS>
#SBATCH --time=<HH:MM:SS>
#SBATCH --output=logs/%x_%j.out

set -eo pipefail

METHOD=${1:-grpo}                          # grpo | kto | ppo
DATA_ROOT=${2:-<PATH_TO_DATASET_ROOT>}     # CLEVR or CUB root; must contain
                                           #   scenes/CLEVR_{train,val}_scenes.json
                                           #   images/{train,val}/
OUTPUT_DIR=<PATH_TO_CHECKPOINTS>/${METHOD} # where checkpoints are written
MODEL=Qwen/Qwen2.5-VL-7B-Instruct          # speaker (Agent 1) model

conda activate interactive_agents          # conda env from interactive_agents.yml
export PYTHONPATH="${PYTHONPATH:-}:$PWD"

# Reward defaults to the listener's text answer.
# To use the listener's logits instead, add: --get_logit_reward True
case "$METHOD" in
  grpo)
    python train_grpo.py \
      --dataset_root_path "$DATA_ROOT" \
      --agent1_model_name "$MODEL" \
      --num_generations 4 \
      --output_dir "$OUTPUT_DIR"
    ;;
  kto)
    python train_kto.py \
      --dataset_root_path "$DATA_ROOT" \
      --agent1_model_name "$MODEL" \
      --output_dir "$OUTPUT_DIR"
    ;;
  ppo)
    python train_ppo.py \
      --dataset_root_path "$DATA_ROOT" \
      --agent1_model_name "$MODEL" \
      --rollout_batch_size 8 \
      --per_device_train_batch_size 1 \
      --gradient_accumulation_steps 8 \
      --save_path "$OUTPUT_DIR"
    ;;
  *)
    echo "Unknown method '$METHOD' (expected grpo, kto or ppo)" >&2
    exit 1
    ;;
esac
