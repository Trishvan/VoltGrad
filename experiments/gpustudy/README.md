# GPU study (Kaggle and Colab)

`gpustudy.py` runs the paper's GPU experiments with the training state kept in real
integer tensors (int8, int16, int32 or int64, the smallest that holds each tensor's width):

| Experiment | Model and data | Optimizer | Methods | Seeds |
|---|---|---|---|---|
| resnet | ResNet-18 (CIFAR form), CIFAR-100, 200 epochs, batch 128 | SGD, momentum 0.9, wd 5e-4, cosine | float, dbw, cap, clip, sgd8, floor, stoch | 1, 2, 3 |
| tx | byte-level GPT, 6 layers, width 512 (19.3M parameters), FineWeb-Edu, 0.5B bytes | AdamW, betas 0.9/0.95, wd 0.1 | float, dbw, cap, clip, adam8 | 1, 2, 3 |

That is 36 runs. `dbw` rounds to nearest in the ResNet runs; `floor` and `stoch` are the
same rule with rounding down and stochastic rounding, for the rounding study. The transformer
runs round stochastically, as in `../txstudy`. `sgd8` and `adam8` are the bitsandbytes 8-bit
optimizers. The forward and backward passes of every method run in float16 mixed precision on
a float32 working copy of the weights, made from the integers at each step and freed after it;
only the stored state is rounded.

Each run records test accuracy (ResNet) or held-out bits per byte (transformer), the bits per
parameter of each stored tensor, the bytes of the state actually held in GPU memory, PyTorch's
peak allocated GPU memory over two 20-step windows (at 10 % and 90 % of training), time per step,
and a SHA-256 of the final state.

## 1. Test on Colab (about 15 minutes)

Runtime → Change runtime type → T4 GPU, then open `gpustudy.ipynb` or run:

```
!git clone --depth 1 https://github.com/Trishvan/VoltGrad /tmp/VoltGrad
!pip install -q bitsandbytes
!python /tmp/VoltGrad/experiments/gpustudy/gpustudy.py selftest
!python /tmp/VoltGrad/experiments/gpustudy/gpustudy.py bench
```

`selftest` checks the storage rules, then trains every method on tiny models three times: straight
through, again, and stopped at step 7 and resumed from its checkpoint. The last must end in the
same state as the first (same SHA-256) or the test fails. `bench` times each method at full size
on synthetic data and prints the GPU hours each run and the whole plan will take on that GPU.

## 2. Full runs on Kaggle

Settings: Accelerator **GPU T4 x2**, Internet **on**. Then **Save Version → Save & Run All**, with
the notebook's `MODE = "full"`. The queue runs up to `PER_GPU` jobs on each GPU (default 2) where
their memory fits, never more jobs than CPU cores; seed 1 first, and within a seed the job with the
least time left first. It stops cleanly after 11 hours, checkpointing the runs in progress into the
version's output (`/kaggle/working/gpustudy`). `cotest` measures whether sharing a GPU pays on your
hardware; with `PER_GPU = 1` the queue runs one job per GPU. Each result records how many jobs
shared its GPU when it started, so time-per-step figures for the paper should come from `bench`,
which runs each job alone.

To continue: in the next version, **Add Input → Your Work → this notebook's output** (its latest
version), and save and run again. The script copies the earlier results and checkpoints in from
`/kaggle/input` and carries on. Repeat until `status` shows 36 of 36 done; `summary` then writes
`summary.csv` with the mean and SD over seeds of each method.

Watch the GPU quota meter: if `bench` projects more hours than you have, lower `epochs` (resnet)
or `tokens` (tx) in `EXPS` at the top of the script before the first full run, and say so in the paper.

## Commands

```
python gpustudy.py selftest | bench | prepare | status | summary
python gpustudy.py cotest
python gpustudy.py queue --gpus 0,1 --hours 11 --per_gpu 2 [--only resnet]
python gpustudy.py run --exp tx --method dbw --seed 1 [--set tokens=2e6]
```

Data go to `/tmp/gpustudy-data`: CIFAR-100 through torchvision, and FineWeb-Edu's shard
`sample/10BT/013_00000.parquet` turned into `fw_train.u8` and `fw_test.u8` by
`../txstudy/prepare_fineweb.py`, which checks their SHA-256 against the paper's files.
