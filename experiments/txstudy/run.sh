#!/bin/sh
# Runs every configuration of the transformer study (Section 6.8 of the paper).
# Needs Python 3.10+, numpy and PyTorch (CPU is enough). One run of 10M bytes takes about
# 15 minutes on one core of a recent x86 CPU; the whole set is about 40 runs.
#
#   python experiments/txstudy/prepare_fineweb.py 013_00000.parquet fw     # once
#   sh experiments/txstudy/run.sh fw out                                     # all runs
#   python experiments/tables_r3.py --tx out                                 # the tables
#
# Each line of runs.txt is "<set> <arguments>": tune runs use fw_tune.u8 and 5M bytes,
# final runs fw_test.u8, 10M bytes, lr 8e-3 and seeds 1-3, memory runs seed 1 only.
set -e
D=${1:-fw}
O=${2:-out}
HERE=$(dirname "$0")
mkdir -p "$O"
grep -v '^#' "$HERE/runs.txt" | while read -r set args; do
  case $set in
    tune)   python "$HERE/txstudy.py" --data "$D/fw_train.u8" --val "$D/fw_tune.u8" --tokens 5e6 --threads 1 --out "$O/tune.jsonl" $args ;;
    final)  for s in 1 2 3; do
              python "$HERE/txstudy.py" --data "$D/fw_train.u8" --val "$D/fw_test.u8" --tokens 1e7 --lr 8e-3 --threads 1 --seed $s --out "$O/final.jsonl" $args
            done ;;
    memory) python "$HERE/txstudy.py" --data "$D/fw_train.u8" --val "$D/fw_test.u8" --tokens 1e7 --lr 8e-3 --threads 1 --seed 1 --out "$O/memory.jsonl" $args ;;
  esac
done
