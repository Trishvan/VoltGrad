"""Tables 9 to 12 of the paper (sensitivity capping on CIFAR-10, the transformer study and its
measured memory), computed from the JSON lines in experiments/results.

python experiments/tables_r3.py                     # published results
python experiments/tables_r3.py --cnn my.jsonl      # your own CNN runs (cnn.jsonl format)
python experiments/tables_r3.py --tx outdir         # your own transformer runs (run.sh output)
python experiments/tables_r3.py --json numbers.json # also write every number as JSON

Differences are paired by seed and given as mean ± half-width of the 95% t interval.
"""
import argparse
import json
import math
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}  # t(0.975, n - 1)


def load(*files):
    R = {}
    for f in files:
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if r.get("ep", True):
                R[r["name"], r["seed"]] = r
    return R


def mean(x):
    return sum(x) / len(x)


def sd(x):
    m = mean(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1))


def paired(a, b):
    d = [x - y for x, y in zip(a, b)]
    return mean(d), T95[len(d) - 1] * sd(d) / math.sqrt(len(d))


# ---------------------------------------------------------------- CIFAR-10 CNN
NP = 70762                                  # parameters
ACT = [16 * 1024, 32 * 256, 64 * 64, 64 * 16]  # activations kept for backward, per sample, layers 1-4
INP, BATCH = 3072, 64                       # input bytes per sample, batch size


def cnn(files, out):
    R = load(*files)
    seeds = (1, 2, 3)
    acc = lambda n: [R[n, s]["ep"][-1]["acc"] * 100 for s in seeds]
    f32 = acc("float32")
    rows = []
    for n, label in (("float32", "Float32"), ("dbw-11-8-8", "DBW 11/8/8"), ("fixed-clip", "Fixed clip (9-bit weights, 5-bit momentum)"),
                     ("cap", "Sensitivity capping"), ("cap-act", "Sensitivity capping, activations too")):
        a = acc(n)
        w = [mean([R[n, s]["ep"][-1][k] for s in seeds]) for k in "wvg"]
        if n == "cap-act":
            ab = mean([sum(c * (k + 1) for c, k in zip(ACT, R[n, s]["act_widths"])) / sum(ACT) for s in seeds])
            ib = 8
        else:
            ab, ib = 32.0, 32
        state = sum(w) * NP / 8 / 1e6
        act = BATCH * (sum(ACT) * ab + INP * ib) / 8 / 1e6
        d = paired(a, f32) if n != "float32" else (0.0, 0.0)
        rows.append(dict(key=n, label=label, acc=mean(a), acc_sd=sd(a), diff=d[0], diff_h=d[1], w=w[0], v=w[1], g=w[2], total=sum(w),
                         act_bits=ab, state_mb=state, act_mb=act, mem_mb=state + act))
    comp = {f"{x}-{y}": paired(acc(x), acc(y)) for x, y in (("cap", "fixed-clip"), ("cap", "dbw-11-8-8"), ("cap-act", "dbw-11-8-8"), ("cap-act", "cap"))}
    print("Table 9. CIFAR-10, sensitivity capping (3 seeds)")
    print(f"{'method':44s} {'acc %':>13s} {'vs float32':>14s} {'w':>5s} {'v':>5s} {'g':>5s} {'state':>6s} {'act bits':>8s} {'memory MB':>9s}")
    for r in rows:
        print(f"{r['label']:44s} {r['acc']:6.2f} ± {r['acc_sd']:.2f} {r['diff']:+6.2f} ± {r['diff_h']:.2f} {r['w']:5.1f} {r['v']:5.1f} {r['g']:5.1f} {r['total']:6.1f} {r['act_bits']:8.2f} {r['mem_mb']:9.2f}")
    for k, (m, h) in comp.items():
        print(f"  {k}: {m:+.2f} ± {h:.2f}")
    out["cnn"] = {"rows": rows, "pairs": {k: {"mean": m, "h": h} for k, (m, h) in comp.items()}}


def cnn_validation(file, out):
    rows = []
    for line in open(file, encoding="utf-8"):
        r = json.loads(line)
        e = r["ep"][-1]
        rows.append(dict(name=r["name"], tau=r["tau"], qa=r["qa"], taua=r["taua"], acc=e["acc"] * 100, w=e["w"], v=e["v"], g=e["g"], act_widths=r["act_widths"]))
    print("\nCIFAR-10 validation runs (45,000 training / 5,000 held-out images, 4 epochs, seed 1)")
    for r in rows:
        print(f"  {r['name']:10s} tau {r['tau']:<5g} qa {r['qa']:>2d} taua {r['taua']:<5g} acc {r['acc']:.2f}  w {r['w']:.1f} v {r['v']:.1f} g {r['g']:.1f}  act widths {r['act_widths']}")
    out["cnn_validation"] = rows


# ---------------------------------------------------------------- transformer
TXN = [("float", "Float32"), ("dbw-10-6-6-10", "DBW"), ("cap0.05-10-6-6-10", "Sensitivity capping, τ = 0.05"),
       ("capu0.05-10-6-6-10", "Adam-aware capping, τ = 0.05"), ("clip-12-10-8-11", "Fixed clip (12/10/8/11 bits)")]


def tx(final, tune, memory, out):
    R = load(final)
    seeds = sorted({s for _, s in R})
    bpb = lambda n: [R[n, s]["val"] / math.log(2) for s in seeds]
    f32 = bpb("float")
    rows = []
    print("\nTable 10. Transformer, held-out bits per byte (fw_test) and bits per parameter of the training state")
    for n, label in TXN:
        b = bpb(n)
        bits = {k: mean([R[n, s]["avg_bits"][k] for s in seeds]) for k in "wgmv"}
        d = paired(b, f32) if n != "float" else (0.0, 0.0)
        per = [x - y for x, y in zip(b, f32)]
        rows.append(dict(key=n, label=label, bpb=mean(b), lo=min(b), hi=max(b), diff=d[0], diff_h=d[1], per_seed_diff=per, total=sum(bits.values()), **bits))
        print(f"  {label:34s} {mean(b):.3f} ({min(b):.3f}-{max(b):.3f})  vs float32 {d[0]:+.3f} ± {d[1]:.3f}  per seed {[round(x, 3) for x in per]}  "
              f"w {bits['w']:.1f} g {bits['g']:.1f} m {bits['m']:.1f} v {bits['v']:.1f} = {sum(bits.values()):.1f}")
    out["tx"] = {"rows": rows, "seeds": seeds, "params": R["float", seeds[0]]["params"], "tokens": R["float", seeds[0]]["tokens"]}
    T = [json.loads(l) for l in open(tune, encoding="utf-8")]
    print("\nTransformer tuning runs (fw_tune, 5M bytes, seed 1)")
    for r in T:
        print(f"  {r['name']:26s} lr {r['lr']:<7g} held-out {r['val'] / math.log(2):.3f} bits/byte  state bits {r['avg_bits_total']:.1f}")
    out["tx_tune"] = [dict(name=r["name"], lr=r["lr"], bpb=r["val"] / math.log(2), bits=r["avg_bits_total"]) for r in T]
    M = [json.loads(l) for l in open(memory, encoding="utf-8")]
    ref = {r["name"]: r for r in M}["float"]
    print("\nTable 11. Transformer, measured packed memory (seed 1)")
    mrows = []
    for r in M:
        m = r["mem_final"]
        tot = r["mem_peak_state"] + r["act_bytes"]
        reft = ref["mem_peak_state"] + ref["act_bytes"]
        same = abs(r["val"] - R[r["name"], 1]["val"]) < 1e-12
        mrows.append(dict(key=r["name"], w=m["w"], g=m["g"], m=m["m"], v=m["v"], final=m["state"], peak=r["mem_peak_state"], act=r["act_bytes"],
                          peak_share=r["mem_peak_state"] / ref["mem_peak_state"], final_share=m["state"] / ref["mem_final"]["state"],
                          total=tot, total_share=tot / reft, same_loss=same))
        print(f"  {r['name']:20s} state peak {r['mem_peak_state'] / 1e6:6.2f} MB ({100 * r['mem_peak_state'] / ref['mem_peak_state']:5.1f}%), final {m['state'] / 1e6:6.2f} MB, "
              f"activations {r['act_bytes'] / 1e6:6.1f} MB, total {100 * tot / reft:5.1f}%, test loss equal to the seed-1 run of Table 10: {same}")
    out["tx_memory"] = mrows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cnn", nargs="*", default=[os.path.join(RES, "cnn.jsonl"), os.path.join(RES, "cnn_capping.jsonl")])
    p.add_argument("--tx", default=os.path.join(RES, "txstudy"))
    p.add_argument("--json")
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):  # τ and ± may not encode on a Windows console
        sys.stdout.reconfigure(encoding="utf-8")
    out = {}
    cnn(a.cnn, out)
    cnn_validation(os.path.join(RES, "cnn_capping_validation.jsonl"), out)
    tx(os.path.join(a.tx, "final.jsonl"), os.path.join(a.tx, "tune.jsonl"), os.path.join(a.tx, "memory.jsonl"), out)
    if a.json:
        json.dump(out, open(a.json, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
