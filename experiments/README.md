# DBW paper experiments

Everything in Sections 5 and 6 of the paper is produced here.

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
