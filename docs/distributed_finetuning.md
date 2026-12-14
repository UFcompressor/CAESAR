# Fine-tune CAESAR on multiple GPUs with Slurm

Slurm starts one launcher per node. Each launcher starts one PyTorch
worker per GPU. All workers fine-tune **one CAESAR foundation model**
using `DistributedDataParallel` (DDP) and NCCL to synchronize gradients.
For independent compression jobs, see
[NGLR on multiple GPUs](nglr.md#running-on-multiple-gpus).

## Prepare the run

1. Activate a CUDA-enabled PyTorch environment available on every node.
   Run the commands from the repository root on shared storage.
2. Copy `examples/config_adios.example.yaml` to `config.yaml` and set
   `data_path`, `train_subset` and `test_subset` for your data. For NPZ data,
   use `examples/config_npz.example.yaml` and replace `example_adios` below
   with `example_npz`. Use disjoint subsets for held-out evaluation.
3. Replace `/path/to/checkpoint.pt` below with your starting weights.
   Add any partition, account, memory or time options your cluster requires
   to `sbatch` before the script name.

## Submit and verify

The example uses two nodes with three GPUs each. To check communication
across the six workers before fine-tuning, run the following command.

```bash
CAESAR_NCCL_CHECK_ONLY=1 sbatch examples/train_ft.slurm --batch_size 120
```

Look for `NCCL check passed` from each rank in `caesar-FT-<job-id>.out`.
This check exits before loading the dataset or weights. Submit the training
job separately.

```bash
sbatch examples/train_ft.slurm \
  --config config.yaml \
  --train_set example_adios --test_set example_adios \
  --pretrain /path/to/checkpoint.pt \
  --batch_size 120 --iterations 100 --lr 0.00001
```

To change the allocation, override `--nodes` and `--gpus-per-node` before
the script name, for example `sbatch --nodes=2 --gpus-per-node=4 examples/train_ft.slurm ...`.
Use a numeric GPU count. The script reads it from `SLURM_GPUS_PER_NODE`
and starts that many workers on each node.

For the six-GPU example, rank 0 should print the following line.

```text
Loading data: ranks=6 global_batch=120 local_batch=20 synchronized_steps=16666
```

At completion, check for `step=16666/16666` and `Training complete.` in
the log. Rank 0 writes the configuration, metrics and weights under
`snapshots/ft-<job-id>/`. The final checkpoint for this example is
`model_bs120_ep100k_final.pt`.

## How to count training steps

The trainer uses a step budget. The number of epochs depends on the number
of complete batches available to the workers. The `ep100k` filename label
records the requested budget and does not give the epoch count.

| Quantity | Calculation | Six-GPU example |
| --- | --- | ---: |
| GPU workers | 2 nodes × 3 workers per node | 6 |
| Samples per GPU per step | global batch 120 ÷ 6 | 20 |
| Synchronized optimizer steps | floor(100 × 1,000 ÷ 6) | 16,666 |
| Samples processed if completed, including repeats | 16,666 × 120 | 1,999,920 |

The global batch must divide evenly across workers. The trainer interprets
`--iterations` in thousands of rank-iterations. Each synchronized update
uses one iteration per worker, leaving four unused in this example.
To request **100,000 synchronized updates** on six GPUs, change
`--iterations 100` to `--iterations 600`.

## Example methods paragraph

Adapt this wording to your hardware and report completed steps
from the job log alongside the dataset ranges and checkpoint identity.

> We configured CAESAR fine-tuning using six GPUs across two compute
> nodes, with three GPUs per node. Each GPU ran one
> PyTorch DistributedDataParallel worker. NCCL synchronized gradients
> across workers. We used Adam with an initial learning rate of 10⁻⁵ and
> a global batch of 120 samples (20 per GPU). The training budget allowed
> 16,666 synchronized optimizer updates.

## Slurm script

{download}`Download train_ft.slurm <../examples/train_ft.slurm>`

```{literalinclude} ../examples/train_ft.slurm
:language: bash
```
