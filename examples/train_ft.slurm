#!/bin/bash
#SBATCH --job-name=caesar-FT
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=3
#SBATCH --output=caesar-FT-%j.out
#SBATCH --error=caesar-FT-%j.err

# Submit from the repository root with the training environment active.
set -eu
cd "$SLURM_SUBMIT_DIR"

node_list=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
export MASTER_ADDR=${node_list%%$'\n'*}
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))

# Each node expands its own SLURM_NODEID inside the srun task.
srun --ntasks="$SLURM_JOB_NUM_NODES" --ntasks-per-node=1 --kill-on-bad-exit=1 bash -c '
    exec python3 -m torch.distributed.run \
        --nnodes="$SLURM_JOB_NUM_NODES" --nproc-per-node="$SLURM_GPUS_PER_NODE" \
        --node-rank="$SLURM_NODEID" \
        --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
        --module pyCAESAR.train_vae3d \
        --save_path "snapshots/ft-${SLURM_JOB_ID}" "$@"
' bash "$@"
