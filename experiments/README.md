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

# 3. cost of packed access, on an idle machine
go test -bench . -count 10 ./experiments/packbench
```

`experiments/results/` holds the JSON lines behind the published tables. Each record has the
configuration, per-epoch accuracy and widths, every widening event, clip counts and a hash of the
final weights.

| Field | Meaning |
| --- | --- |
| `rule` | `repo`: each product is shifted to Q16 before summing, as in `voltgrad/core`; `wide`: raw products are summed and shifted once in the optimizer |
| `round` | `floor`, `nearest` or `stoch`, applied to every shift |
| `opt_round` | overrides `round` in the optimizer only; `nearest` equals `OptimizerConfig{Rounding: RoundNearest}` |
| `fw` | fractional bits of the stored weights |
| `policy` | `static32`, `dbw`, or `sat` (clip to `sat` bits) |

The name `optnearest` marks the corrected optimizer used for Table 2; `dbw` and `static32` use floor
rounding. `configs/lr_*.jsonl` are the learning-rate runs on held-out training data.

The `wide` rule and stochastic rounding exist only in the study code, not yet in `voltgrad/core`.
