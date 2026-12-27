"""Print accuracy, paired differences and widths from the JSON lines in experiments/results.

usage: python experiments/tables.py experiments/results/fashion.jsonl [reference configuration]
"""
import collections, json, sys
import numpy as np
from scipy import stats

runs = collections.defaultdict(dict)
for line in open(sys.argv[1]):
    r = json.loads(line)
    runs[r["name"]][r["seed"]] = r
ref = sys.argv[2] if len(sys.argv) > 2 else "float"
acc = lambda r: 100 * r["ep"][-1]["acc"]
print(f"{'configuration':24s} {'accuracy':>14s} {'vs ' + ref:>18s} {'final bits':>10s} {'mean bits':>9s}")
for name, by in runs.items():
    a = np.array([acc(r) for r in by.values()])
    d = np.array([acc(by[s]) - acc(runs[ref][s]) for s in by])
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    w = ""
    if by[min(by)]["ep"][-1]["wbits"]:
        fin = np.mean([np.dot(r["ep"][-1]["wbits"], r["params"]) / sum(r["params"]) for r in by.values()])
        w = f"{fin:10.1f} {np.mean([r['avg_weight_bits_over_training'] for r in by.values()]):9.1f}"
    print(f"{name:24s} {a.mean():6.2f} ± {a.std(ddof=1):5.2f} {d.mean():+8.2f} ± {h:5.2f}  {w}")
