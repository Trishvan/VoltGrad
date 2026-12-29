# DBW paper experiments

Everything in Sections 5 and 6 of the paper is produced here. The paper's results use the release
tagged `paper-v2`.

## Tables in the paper

Every table with results is recomputed from the per-run files in `results/` by one command, without
running any training:

```bash
pip install numpy scipy
python experiments/tables_r2.py     # Tables 2 to 8
python experiments/tables_r3.py --cnn experiments/results/cnn.jsonl experiments/results/cnn_capping.jsonl \
                                --tx experiments/results/txstudy   # Tables 9 to 11
```

| Table | Content | Runs that produce the results | Results used |
| --- | --- | --- | --- |
| 1 | Execution paths in VoltGrad | none (describes `voltgrad/core` and the Vulkan paths) | – |
| 2 | Storage policies, Fashion-MNIST and digits | `dbwstudy` with `configs/fashion.jsonl`, `configs/digits.jsonl` | `fashion.jsonl`, `digits.jsonl` |
| 3 | Rounding rule, fully connected networks | as Table 2 | `fashion.jsonl`, `digits.jsonl` |
| 4 | Rounding rule, CIFAR-10 network | `cnn` with `cnnstudy/configs.txt`, seeds 1–3 | `cnn.jsonl` |
| 5 | Fractional bits, wide rule | as Table 2 | `fashion.jsonl`, `digits.jsonl` |
| 6 | CIFAR-10 training state | as Table 4 | `cnn.jsonl` |
| 7 | Training state on Fashion-MNIST | `dbwstudy` with `configs/fashion_state.jsonl`; the momentum widths of the 16-bit and wide-rule rows | `fashion_state.jsonl`, `fashion_momentum_width.jsonl`, `laptop/steps.json` (compact Vulkan row) |
| 8 | Time and instruction count of one step | `go test -run xxx -bench Train -benchtime 60x -count 5 ./experiments/packbench` on the laptop, twice; `./experiments/mcu/run.sh` | `laptop/steps.json`, `mcu.txt` |
| 9 | Sensitivity capping on CIFAR-10 | `cnn` with `cnnstudy/capping.txt`, seeds 1–3 (below) | `cnn.jsonl`, `cnn_capping.jsonl` |
| 10, 11 | Transformer with Adam | `txstudy/run.sh` (below) | `txstudy/final.jsonl`, `txstudy/memory.jsonl` |

`tables_r2.py` also checks Proposition 1 on the stored hashes: DBW and static Q16.16 give the same
final weights in every paired run. The step times of Table 8 are medians over two sessions of five
repetitions each on an Intel Core i5-1135G7; `laptop/steps.json` holds all ten values per row, and the
script checks them against the raw benchmark logs in `results/laptop/`, which hold five of the ten
values of each row; the log of the other session was not kept. The instruction counts are deterministic: `mcu.txt` is the output of `mcu/run.sh` and
running it again gives the same numbers.

## Running the experiments

```bash
# data: scikit-learn digits (bundled) and Fashion-MNIST (git clone of zalandoresearch/fashion-mnist)
pip install numpy scikit-learn
mkdir data && python experiments/prepare.py <fashion-mnist>/data/fashion data

go build -o dbwstudy ./experiments/dbwstudy

# 1. bit equality of the study code, the CPU engine and both Vulkan paths (floor and nearest)
./dbwstudy -verify -data data/digits.bin -epochs 10

# 2. all configurations, one JSON object per run
./dbwstudy -data data/digits.bin  -cfgs experiments/configs/digits.jsonl  -out digits.jsonl
./dbwstudy -data data/fashion.bin -cfgs experiments/configs/fashion.jsonl -out fashion.jsonl

python experiments/tables.py digits.jsonl
python experiments/tables.py fashion.jsonl

# low-precision momentum and gradients on the same two datasets
./dbwstudy -data data/digits.bin  -cfgs experiments/configs/digits_state.jsonl  -out digits_state.jsonl
./dbwstudy -data data/fashion.bin -cfgs experiments/configs/fashion_state.jsonl -out fashion_state.jsonl

# 3. time of packed access and of complete training steps, on an idle machine
go test -run xxx -bench . -benchtime 60x -count 5 ./experiments/packbench

# 4. instruction counts on an emulated Cortex-M3 (arm-none-eabi-gcc, newlib, qemu-system-arm)
./experiments/mcu/run.sh
```

## CIFAR-10 network

`cnnstudy/cnn.c` trains a five-layer CNN with integer arithmetic. It needs gcc and a CPU with AVX-512,
and the binary version of CIFAR-10 (https://www.cs.toronto.edu/~kriz/cifar.html).

```bash
gcc -O3 -march=native -fno-trapping-math -o cnn experiments/cnnstudy/cnn.c -lm
# on Windows (MinGW) add: -Wa,-muse-unaligned-vector-move

# exactness: the fast kernels and plain int64 loops must print the same hash
./cnn -data cifar-10-batches-bin -round 2 -fw 8 -qv 8 -qg 8 -maxsteps 10
./cnn -data cifar-10-batches-bin -round 2 -fw 8 -qv 8 -qg 8 -maxsteps 10 -verify 1

# all runs, about 8 minutes each on one core; configs.txt has one configuration per line
while read -r name args; do for s in 1 2 3; do
  ./cnn -data cifar-10-batches-bin -epochs 10 -os 4 -lr 2097 -seed $s -name $name $args -out cnn.jsonl
done; done < experiments/cnnstudy/configs.txt
```

| Option | Meaning |
| --- | --- |
| `-kind` | 0 integer, 1 float32, 2 QAT, 3 dynamic fixed point, 4 APT |
| `-fw`, `-qv`, `-qg` | fractional bits of weights, momentum and gradient sums; `-qg 32` is the wide rule |
| `-round` | 0 floor, 1 nearest, 2 stochastic |
| `-prodfloor 1` | shift every gradient product with a floor, as `voltgrad/core` does |
| `-sat`, `-vsat` | clip weights or momentum to this many bits; 0 means DBW |
| `-val 1` | train on 45,000 images and test on the last 5,000 training images (used to choose the learning rate) |

A run that reaches sums beyond 2^53 stops and is written with `diverged_step`.

`experiments/results/` holds the JSON lines behind the published tables. Each record has the
configuration, per-epoch accuracy and widths, every widening event, clip counts and a hash of the
final weights.

| Field | Meaning |
| --- | --- |
| `rule` | `repo`: each product is shifted to Q16 before summing, as in `voltgrad/core`; `wide`: raw products are summed and shifted once in the optimizer; `dot`: each sample's gradient is rounded once to `qg` fractional bits, and momentum has `qv` |
| `round` | `floor`, `nearest` or `stoch`, applied to every shift |
| `opt_round` | overrides `round` in the optimizer only; `nearest` equals `OptimizerConfig{Rounding: RoundNearest}` |
| `fw` | fractional bits of the stored weights |
| `policy` | `static32`, `dbw`, or `sat` (clip to `sat` bits) |

The name `optnearest` marks the corrected optimizer used for Table 2; `dbw` and `static32` use floor
rounding. `configs/lr_*.jsonl` are the learning-rate runs on held-out training data.

The `wide` and `dot` rules and stochastic rounding exist only in the study code, not yet in `voltgrad/core`.

## Sensitivity capping (Section 6.7, Table 9)

`cnnstudy/cnn.c` also implements sensitivity capping. With `-tau t`, weights, momentum and gradient
sums are clipped, and a tensor widens only when clipping would discard more than a share `t` of
what it carries. For momentum and gradient sums the share is Σ|x − clip(x)|·|x| over Σ|x|·|x|.
For weights the clipping error is weighed by |momentum| and compared with the progress of the
step, Σ|w − clip(w)|·|v| against Σ|Δw|·|v|. As in DBW, widths never shrink. With `-qa q`, activations kept for the backward pass
are rounded to `q` fractional bits, plus one mask bit for the sign of the ReLU input, and capped by
the same rule with threshold `-taua`.

```bash
# the threshold and activation bits were chosen on held-out training images (4 epochs, seed 1)
while read -r name args; do
  ./cnn -data cifar-10-batches-bin -epochs 4 -val 1 -os 4 -lr 2097 -seed 1 -name $name $args -out cap_val.jsonl
done < experiments/cnnstudy/capping_validation.txt

# the published runs: three configurations, seeds 1-3
while read -r name args; do for s in 1 2 3; do
  ./cnn -data cifar-10-batches-bin -epochs 10 -os 4 -lr 2097 -seed $s -name $name $args -out cap.jsonl
done; done < experiments/cnnstudy/capping.txt

python experiments/tables_r3.py --cnn experiments/results/cnn.jsonl cap.jsonl
```

`results/cnn_capping.jsonl` and `results/cnn_capping_validation.jsonl` are the runs behind Table 9.
Every record carries the hash of the final weights. The published runs were split between an Intel
Core i5-1135G7 under Windows and a cloud machine under Linux. Repeating `cap` seed 3 (first run on the
laptop) and `cap-act` seed 3 (first run in the cloud) from this source on the Linux machine gave the
same final-weight hash as the published records.

Memory in Table 9 is computed from the stored widths: the training state is the sum of the weight,
momentum and gradient widths times 70,762 parameters, and the activations are the 29,696 values per
sample kept for the backward pass, times their width (32 bits in float32, the capped width plus the
mask bit with `-qa`), plus the 3,072 input bytes, for a batch of 64.

## Transformer with Adam (Section 6.8, Tables 10 and 11)

`txstudy/txstudy.py` trains a byte-level transformer (4 layers, width 128, 4 heads, context 256,
858,880 parameters) with Adam on FineWeb-Edu. **The forward and backward passes run in float32.**
After each step, the weights, the gradient and Adam's m and v are rounded stochastically to a
per-tensor power-of-two grid and stored by one rule (`--rule float|dbw|clip|cap|capu`); the next
step starts from the stored values. It therefore measures what storing the training state at low
width costs, not integer arithmetic. Activations stay in float32.

```bash
pip install numpy pyarrow torch
# FineWeb-Edu shard sample/10BT/013_00000.parquet from huggingface.co/datasets/HuggingFaceFW/fineweb-edu
python experiments/txstudy/prepare_fineweb.py 013_00000.parquet fw   # checks the sha256 of all three files
sh experiments/txstudy/run.sh fw out                                  # 34 runs of 7-17 minutes
python experiments/tables_r3.py --tx out
```

`txstudy/runs.txt` lists every run: the tuning runs on `fw_tune.u8`, from which the learning rate
(8e-3, chosen for float32) and the bit settings were picked, the final runs on `fw_test.u8`, which
nothing was tuned on, and the memory runs. In the memory runs, every 50 steps each stored tensor is
packed into a real buffer of its width (two's complement, plus an 8-byte header for its exponent
and width), unpacked and compared with the stored integers, and the buffer sizes are recorded.
The bytes that PyTorch keeps for the backward pass of one step are counted with
`torch.autograd.graph.saved_tensors_hooks`, parameters excluded. The memory runs repeat seed 1 of the
final runs and reproduce their test loss exactly, so the measurement changes nothing.

`results/txstudy/` holds `tune.jsonl`, `final.jsonl` and `memory.jsonl`. The rule `capu` (capping
judged on Adam's update m/√v) is reported in Table 10 as a variant that did not work reliably.

## Integer-only transformer (not evaluated)

`itxstudy/itx.py` trains the same kind of transformer, with RMSNorm and ReLU, entirely in integer
arithmetic: every product is an integer product (checked against 2^53, as in `cnn.c`), and softmax,
normalization, Adam and gradient clipping use integer operations only. `itxstudy/test_itx.py` checks
it against int64 arithmetic, against float64 and against finite differences (13 tests, NumPy only).
A step takes about 7 s on four cores of an i5-1135G7, so we have not trained it to completion and
the paper reports no result from it.

```bash
cd experiments/itxstudy && python test_itx.py
```
