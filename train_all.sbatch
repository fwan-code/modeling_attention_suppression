#!/bin/bash
#SBATCH --job-name=rnn_train
#SBATCH --array=0-3
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%a.log
#SBATCH --partition=gpc2_compute
#SBATCH --qos=normal
#SBATCH --account=gpc2_group

cd ~/modeling_attention_suppression
source .venv/bin/activate
export MPLBACKEND=Agg OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

RUNS=("0 --no-attention --no-suppression"
      "0 --attention --no-suppression"
      "2 --no-attention --no-suppression"
      "2 --attention --suppression")
set -- ${RUNS[$SLURM_ARRAY_TASK_ID]}

python -m rnn.train --input-pattern $1 $2 $3 \
    --epochs 900 --seed 10 --split-seed 10 --output-root runs
