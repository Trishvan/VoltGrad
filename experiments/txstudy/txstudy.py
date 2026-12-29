"""Small byte-level transformer trained with Adam, with the training state stored in low precision.

The forward and backward passes run in float32. After every step the weights, the gradient
and both Adam buffers are rounded to integers on a per-tensor power-of-two grid, as a
fixed-point trainer would store them, and the next step starts from those stored values.
Each tensor's width (bits per element) is set by one of these rules:

  float  no rounding; every tensor counts 32 bits
  dbw    stochastic rounding, width = whatever the values need (never clips)
  clip   stochastic rounding, fixed widths; values outside are clipped
  cap    stochastic rounding, sensitivity capping: the smallest width at which clipping
         loses at most a share tau of what the tensor carries (same rule as cnnstudy/cnn.c)
  capu   as cap, but m and v are judged by how much clipping changes Adam's update
         m / sqrt(v), which is what the weights actually receive

"Relative bits" q set the grid: each tensor's scale is chosen so that its mean absolute
value is between 2^(q-1) and 2^q units. Adam's second moment is stored without a sign bit, and a stored value below one unit of its
grid counts as one unit in the update, which acts like a larger epsilon for those elements.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--data", required=True, help="uint8 file of training bytes")
p.add_argument("--val", required=True, help="uint8 file of held-out bytes")
p.add_argument("--out", default="tx.jsonl")
p.add_argument("--name", default="run")
p.add_argument("--rule", default="float", choices=["float", "dbw", "clip", "cap", "capu"])
p.add_argument("--q", default="12,8,8,12", help="relative bits of weights, gradient, m, v")
p.add_argument("--k", default="12,10,10,14", help="fixed widths for --rule clip (w, g, m, v)")
p.add_argument("--tau", type=float, default=0.2)
p.add_argument("--layers", type=int, default=4)
p.add_argument("--width", type=int, default=128)
p.add_argument("--heads", type=int, default=4)
p.add_argument("--ctx", type=int, default=256)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--tokens", type=float, default=10e6)
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--wd", type=float, default=0.1)
p.add_argument("--warmup", type=int, default=100)
p.add_argument("--eval_every", type=int, default=200)
p.add_argument("--eval_batches", type=int, default=40)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--threads", type=int, default=0)
a = p.parse_args()
if a.threads:
    torch.set_num_threads(a.threads)
torch.manual_seed(a.seed)
np.random.seed(a.seed)
QW, QG, QM, QV = map(int, a.q.split(","))
KW, KG, KM, KV = map(int, a.k.split(","))
B1, B2, EPS = 0.9, 0.95, 1e-8
KMAX = 48

# ---------------------------------------------------------------- data
train = np.memmap(a.data, dtype=np.uint8, mode="r")
val = np.memmap(a.val, dtype=np.uint8, mode="r")
rng = np.random.default_rng(a.seed)


def batch(src, n, r):
    i = r.integers(0, len(src) - a.ctx - 1, n)
    x = np.stack([src[j:j + a.ctx + 1] for j in i]).astype(np.int64)
    return torch.from_numpy(x[:, :-1]), torch.from_numpy(x[:, 1:])


# ---------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__()
        s.h = h
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.fc, s.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(s, x):
        B, T, C = x.shape
        q, k, v = s.qkv(s.ln1(x)).split(C, 2)
        sh = lambda t: t.view(B, T, s.h, C // s.h).transpose(1, 2)
        y = F.scaled_dot_product_attention(sh(q), sh(k), sh(v), is_causal=True)
        x = x + s.proj(y.transpose(1, 2).reshape(B, T, C))
        return x + s.out(F.gelu(s.fc(s.ln2(x))))


class GPT(nn.Module):
    def __init__(s):
        super().__init__()
        d = a.width
        s.tok, s.pos = nn.Embedding(256, d), nn.Embedding(a.ctx, d)
        s.blocks = nn.ModuleList(Block(d, a.heads) for _ in range(a.layers))
        s.ln = nn.LayerNorm(d)
        for n, w in s.named_parameters():  # GPT-2 initialization
            if w.dim() == 2:
                nn.init.normal_(w, 0, 0.02 / math.sqrt(2 * a.layers) if n.endswith(("proj.weight", "out.weight")) else 0.02)
            elif n.endswith("bias"):
                nn.init.zeros_(w)

    def forward(s, x, y):
        h = s.tok(x) + s.pos(torch.arange(x.shape[1]))
        for b in s.blocks:
            h = b(h)
        logits = s.ln(h) @ s.tok.weight.T  # output layer tied to the embedding
        return F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))


model = GPT()
params = [w for w in model.parameters()]
names = [n for n, _ in model.named_parameters()]
N = sum(w.numel() for w in params)


# ---------------------------------------------------------------- storage
def width(xi, signed):
    """bits that the integers in xi need: two's complement, or unsigned for v"""
    hi = xi.max().item()
    if not signed:
        return max(1, int(hi).bit_length())
    lo = xi.min().item()
    return max(2, int(hi).bit_length() + 1, int(-lo - 1).bit_length() + 1 if lo < 0 else 0)


def clipk(xi, k, signed):
    return xi.clamp(-(2.0 ** (k - 1)), 2.0 ** (k - 1) - 1) if signed else xi.clamp(0, 2.0 ** k - 1)


def gate(xi, wt, ref, k, signed):
    """smallest width >= k at which clipping xi loses at most a share tau of sum |ref| |wt|"""
    t = (ref.abs() * wt).sum().item()
    while k < KMAX:
        e = ((xi - clipk(xi, k, signed)).abs() * wt).sum().item()
        if e <= a.tau * t:
            break
        k += 1
    return k


class Stored:
    """one tensor kind of one parameter: its grid exponent and width over time"""

    def __init__(s, q, kfix, signed):
        s.q, s.k, s.kfix, s.signed, s.clips, s.ksum, s.e = q, 2, kfix, signed, 0, 0, 0
        s.last = None

    def store(s, x, wt=None, ref=None, err=None):
        """round x to this tensor's grid and width; returns the value that is kept"""
        if a.rule == "float":
            return x
        m = x.abs().mean().item()
        e = s.q - 1 - math.floor(math.log2(m)) if m > 0 else s.e  # mean |x| lands in [2^(q-1), 2^q)
        s.e = e
        xi = torch.floor(x.double() * 2.0 ** e + torch.rand_like(x, dtype=torch.float64))  # stochastic rounding
        if a.rule == "dbw":
            s.k = min(width(xi, s.signed), KMAX)
        elif a.rule == "clip":
            s.k = s.kfix
        elif err is not None:  # capu: err(xi, clipped) and the total it is compared with
            k, (fn, tot) = max(2, s.k - 1), err
            while k < KMAX and fn(xi, clipk(xi, k, s.signed)) > a.tau * tot(xi):
                k += 1
            s.k = k
        else:
            wt = xi.abs() if wt is None else wt.double().abs()
            ref = xi if ref is None else ref.double() * 2.0 ** e
            s.k = gate(xi, wt, ref, max(2, s.k - 1), s.signed)
        c = clipk(xi, s.k, s.signed)
        s.last = c
        s.clips += int((c != xi).sum().item())
        s.ksum += s.k
        return (c * 2.0 ** -e).float()


st = [{"w": Stored(QW, KW, True), "g": Stored(QG, KG, True), "m": Stored(QM, KM, True), "v": Stored(QV, KV, False)} for _ in params]
M = [torch.zeros_like(w) for w in params]
V = [torch.zeros_like(w) for w in params]
with torch.no_grad():
    for w, s in zip(params, st):
        w.copy_(s["w"].store(w))
        s["w"].ksum = 0


HEADER = 8  # bytes per stored tensor: grid exponent and width


def pack(ints, k, signed):
    """the integers in a k-bit packed buffer (two's complement when signed); returns the buffer"""
    u = ints.to(torch.int64).numpy().reshape(-1)
    if signed:
        u = u & ((1 << k) - 1)
    bits = ((u[:, None] >> np.arange(k - 1, -1, -1)) & 1).astype(np.uint8)
    return np.packbits(bits.reshape(-1)), u.size


def unpack(buf, n, k, signed):
    bits = np.unpackbits(buf)[: n * k].reshape(n, k).astype(np.int64)
    u = (bits << np.arange(k - 1, -1, -1)).sum(1)
    if signed:
        u = np.where(u >= 1 << (k - 1), u - (1 << k), u)
    return u


def measure(check=True):
    """bytes of the stored training state, packed for real; checks the round trip"""
    out = {}
    for kind in "wgmv":
        tot = 0
        for s, w in zip(st, params):
            if a.rule == "float":
                tot += 4 * w.numel()
                continue
            x = s[kind]
            buf, n = pack(x.last, x.k, x.signed)
            if check:
                assert np.array_equal(unpack(buf, n, x.k, x.signed), x.last.to(torch.int64).numpy().reshape(-1)), (kind, x.k)
            tot += buf.nbytes + HEADER
        out[kind] = tot
    return out


def saved_bytes(x, y):
    """bytes PyTorch keeps for the backward pass of one step, parameters excluded"""
    pids = {w.untyped_storage().data_ptr() for w in params}
    seen = {}

    def pk(t):
        st_ = t.untyped_storage()
        if st_.data_ptr() not in pids:
            seen[st_.data_ptr()] = st_.nbytes()
        return t
    with torch.autograd.graph.saved_tensors_hooks(pk, lambda t: t):
        l = model(x, y)
    del l
    return sum(seen.values())


def bits_now():
    if a.rule == "float":
        return {k: 32.0 for k in "wgmv"}
    return {k: sum(s[k].k * w.numel() for s, w in zip(st, params)) / N for k in "wgmv"}


# ---------------------------------------------------------------- training
steps = int(a.tokens // (a.batch * a.ctx))
decay = [w.dim() == 2 for w in params]


def lr_at(t):
    if t < a.warmup:
        return a.lr * (t + 1) / a.warmup
    r = (t - a.warmup) / max(1, steps - a.warmup)
    return a.lr * (0.1 + 0.45 * (1 + math.cos(math.pi * r)))


@torch.no_grad()
def evaluate():
    r = np.random.default_rng(12345)  # the same held-out batches for every run
    model.eval()
    ls = [model(*batch(val, a.batch, r)).item() for _ in range(a.eval_batches)]
    model.train()
    return float(np.mean(ls))


log, memlog = [], []
act_bytes = saved_bytes(*batch(train, a.batch, np.random.default_rng(999)))
t0 = time.time()
for t in range(steps):
    x, y = batch(train, a.batch, rng)
    loss = model(x, y)
    for w in params:
        w.grad = None
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    lr = lr_at(t)
    c1, c2 = 1 - B1 ** (t + 1), 1 - B2 ** (t + 1)
    with torch.no_grad():
        for i, w in enumerate(params):
            s = st[i]
            g = s["g"].store(w.grad)
            mf, vf = B1 * M[i] + (1 - B1) * g, B2 * V[i] + (1 - B2) * g * g
            if a.rule == "capu":
                # v: change of |m| / sqrt(v) when v is clipped; m: change of m / sqrt(v)
                am = mf.double().abs()
                inv = lambda z: z.clamp(min=1).rsqrt()
                V[i] = s["v"].store(vf, err=(lambda xi, c: (am * (inv(c) - inv(xi))).sum().item(), lambda xi: (am * inv(xi)).sum().item()))
                iv = V[i].double().clamp(min=2.0 ** -s["v"].e).rsqrt()
                M[i] = s["m"].store(mf, err=(lambda xi, c: ((xi - c).abs() * iv).sum().item(), lambda xi: (xi.abs() * iv).sum().item()))
            else:
                M[i] = s["m"].store(mf)
                V[i] = s["v"].store(vf)
            # a stored v of 0 only says that v is below one unit of its grid; never divide by less
            vd = V[i] if a.rule == "float" else V[i].clamp(min=2.0 ** -s["v"].e)
            step = lr * (M[i] / c1) / ((vd / c2).sqrt() + EPS)
            if decay[i]:
                step = step + lr * a.wd * w
            # weights: clipping error is weighed by |m|, against the progress of this step
            w.copy_(s["w"].store(w - step, wt=M[i], ref=step))
    if t % 50 == 0 or t == steps - 1:
        mem = measure()
        memlog.append({"step": t, **mem, "state": sum(mem.values())})
        rec = {"step": t, "tokens": (t + 1) * a.batch * a.ctx, "loss": loss.item(), "lr": lr, "sec": time.time() - t0, **{"bits_" + k: v for k, v in bits_now().items()}}
        if t % a.eval_every == 0 or t == steps - 1:
            rec["val"] = evaluate()
        log.append(rec)
        print(json.dumps(rec), flush=True)

n = max(1, steps)
avg = {k: (32.0 if a.rule == "float" else sum(s[k].ksum / n * w.numel() for s, w in zip(st, params)) / N) for k in "wgmv"}
res = {"name": a.name, "rule": a.rule, "q": a.q, "k": a.k, "tau": a.tau, "seed": a.seed, "params": N, "steps": steps, "tokens": steps * a.batch * a.ctx,
       "layers": a.layers, "width": a.width, "ctx": a.ctx, "batch": a.batch, "lr": a.lr,
       "val_file": os.path.basename(a.val), "val": log[-1]["val"], "val_bits_per_byte": log[-1]["val"] / math.log(2), "avg_bits": avg, "avg_bits_total": sum(avg.values()),
       "final_bits": bits_now(), "act_bytes": act_bytes, "mem_final": memlog[-1], "mem_peak_state": max(m["state"] for m in memlog),
       "mem_log": memlog, "header_bytes": HEADER, "clips": {k: sum(s[k].clips for s in st) for k in "wgmv"}, "sec": time.time() - t0, "log": log}
with open(a.out, "a") as f:
    f.write(json.dumps(res) + "\n")
print("RESULT", a.name, "val", round(res["val"], 4), "bits", round(res["avg_bits_total"], 2), avg)
