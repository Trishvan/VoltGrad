#!/usr/bin/env python3
"""GPU study: ResNet-18 on CIFAR-100 (SGD with momentum) and a 20M-parameter byte-level
transformer on FineWeb-Edu (AdamW), with the training state kept in real integer tensors.
Written for Kaggle (2 x T4) and Colab (1 x T4); it also runs on a CPU for the self-test.

What is rounded. After every step the weights, the gradient and the optimizer state are
rounded to integers on a per-tensor power-of-two grid, as in ../txstudy/txstudy.py: each
tensor's scale puts its mean absolute value between 2^(q-1) and 2^q units. The integers are
kept in int8, int16, int32 or int64 tensors, the smallest that holds the tensor's width, and
they are the only copy of the state between steps. Each step makes a float32 working copy of
the weights from them, runs the forward and backward passes on it in float16 mixed precision
(float32 with --set amp=false), updates the integers and frees the working copy. So only the
stored state is rounded; the arithmetic is floating point, the same for every method.

Methods
  resnet (SGD, momentum 0.9, weight decay 5e-4, cosine schedule, 200 epochs)
    float   float32 weights and momentum (torch.optim.SGD)
    dbw     widths grow as the values need and never clip; rounding to nearest
    floor   dbw with rounding down          stoch   dbw with stochastic rounding
    cap     sensitivity capping, tau 0.05   clip    fixed widths w, g, m = 12, 10, 8 bits
    sgd8    bitsandbytes SGD8bit (8-bit momentum) on float32 weights
  tx (AdamW, betas 0.9/0.95, weight decay 0.1 on matrices, 0.5B bytes)
    float, dbw, cap, clip (w, g, m, v = 12, 10, 8, 11 bits) with stochastic rounding, as in
    the paper's transformer study; adam8 is bitsandbytes AdamW8bit on float32 weights

Commands
  selftest   storage checks, then every method on tiny models: a straight run, a repeat and a
             run stopped mid-way and resumed from its checkpoint must end in identical state
  bench      times every method at full size (synthetic data) and projects the GPU hours
  prepare    downloads CIFAR-100 and builds the FineWeb-Edu byte files (sha256 checked)
  cotest     throughput of jobs alone and two at a time on one GPU
  queue      runs the paper's runs, up to 2 per GPU (shortest first), and stops cleanly before --hours run out;
             run it again (in a new session) and it carries on from the checkpoints
  run        one run: --exp resnet|tx --method NAME --seed N
  status     which runs are done, part done or not started
  short      one line for each tagged run (the notebook's short checks)
  summary    mean and SD over seeds of each method, written to summary.csv

Every run writes results/<name>.json when it finishes and keeps ckpt/<name>.pt while it is
part done (saved every 30 minutes and before the deadline). The data order, the augmentation
and the rounding noise are all drawn from (seed, step), so a resumed run continues exactly
where the stopped one was.
"""
import argparse
import glob
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time

if len(sys.argv) > 1 and sys.argv[1] == "selftest":  # must be set before cuBLAS starts
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
KMAX = 48          # widest width a tensor may take
HEADER = 8         # bytes per stored tensor for its grid exponent and width
B1, B2, EPS = 0.9, 0.95, 1e-8
PAUSED = 3         # exit code of a run that stopped at its deadline and will resume

EXPS = {
    "resnet": dict(epochs=200, batch=128, lr=0.1, momentum=0.9, wd=5e-4, q="10,6,6", k="12,10,8", tau=0.05,
                   base=64, blocks="2,2,2,2", eval_every=10, log_every=100, amp=True, chunk=1 << 20, memwin=20,
                   ckpt_minutes=30.0, fake=0),
    "tx": dict(tokens=5e8, batch=64, ctx=512, layers=6, width=512, heads=8, lr=3e-3, warmup=500, wd=0.1,
               q="10,6,6,10", k="12,10,8,11", tau=0.05, clip_norm=1.0, eval_every=1000, eval_batches=100,
               log_every=50, amp=True, chunk=1 << 20, memwin=20, ckpt_minutes=30.0, fake=0,
               val="test"),  # val=tune scores on fw_tune, for choosing settings without touching fw_test
}
METHODS = {
    "resnet": {"float": ("float", None), "dbw": ("dbw", "nearest"), "floor": ("dbw", "floor"),
               "stoch": ("dbw", "stoch"), "cap": ("cap", "nearest"), "clip": ("clip", "nearest"),
               "sgd8": ("bnb", None)},
    "tx": {"float": ("float", None), "dbw": ("dbw", "stoch"), "cap": ("cap", "stoch"),
           "clip": ("clip", "stoch"), "adam8": ("bnb", None)},
}
if os.environ.get("GS_TEST_TINY"):  # only for testing the queue on tiny models with synthetic data
    EXPS["resnet"].update(base=8, blocks="1,1,1,1", batch=32, epochs=2, eval_every=1, log_every=4, fake=256)
    EXPS["tx"].update(layers=2, width=32, heads=2, ctx=32, batch=8, tokens=8 * 32 * 16, warmup=3, eval_every=8,
                      eval_batches=2, log_every=4, fake=200_000)
# the runs the paper needs, seed 1 of everything first so that a part-finished plan is usable
PLAN = [(e, m, s) for s in (1, 2, 3)
        for e, ms in (("tx", ["float", "dbw", "cap", "clip", "adam8"]),
                      ("resnet", ["float", "dbw", "cap", "clip", "sgd8", "floor", "stoch"]))
        for m in ms]


def default_out():
    if os.path.isdir("/kaggle/working"):
        return "/kaggle/working/gpustudy"
    if os.path.isdir("/content/drive/MyDrive"):
        return "/content/drive/MyDrive/gpustudy"
    return os.path.abspath("gpustudy-out")


def make_cfg(exp, method, seed, over=None, tag=""):
    c = dict(EXPS[exp])
    c.update(over or {})
    rule, rounding = METHODS[exp][method]
    c.update(exp=exp, method=method, seed=int(seed), rule=rule, rounding=rounding)
    c["name"] = f"{exp}-{method}-s{seed}" + (f"-{tag}" if tag else "")
    return c


# ---------------------------------------------------------------- data
CIFAR_MEAN, CIFAR_STD = (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)


class CifarData:
    """CIFAR-100 held on the device as uint8; random crop (pad 4) and flip done on the device"""

    def __init__(s, root, dev, fake=0):
        if fake:
            g = torch.Generator().manual_seed(0)
            xtr = torch.randint(0, 256, (fake, 3, 32, 32), dtype=torch.uint8, generator=g)
            ytr = torch.randint(0, 100, (fake,), generator=g)
            xte = torch.randint(0, 256, (max(200, fake // 8), 3, 32, 32), dtype=torch.uint8, generator=g)
            yte = torch.randint(0, 100, (xte.shape[0],), generator=g)
        else:
            import torchvision
            tr = torchvision.datasets.CIFAR100(os.path.join(root, "cifar"), train=True, download=True)
            te = torchvision.datasets.CIFAR100(os.path.join(root, "cifar"), train=False, download=True)
            xtr, ytr = torch.from_numpy(tr.data).permute(0, 3, 1, 2).contiguous(), torch.tensor(tr.targets)
            xte, yte = torch.from_numpy(te.data).permute(0, 3, 1, 2).contiguous(), torch.tensor(te.targets)
        s.xtr, s.ytr, s.xte, s.yte = xtr.to(dev), ytr.to(dev), xte.to(dev), yte.to(dev)
        s.mean = torch.tensor(CIFAR_MEAN, device=dev).view(1, 3, 1, 1)
        s.std = torch.tensor(CIFAR_STD, device=dev).view(1, 3, 1, 1)
        s.dev, s.N = dev, xtr.shape[0]
        s.nbytes = sum(t.nbytes for t in (s.xtr, s.ytr, s.xte, s.yte))

    def norm(s, x):
        return ((x.float() / 255 - s.mean) / s.std).contiguous(memory_format=torch.channels_last)

    def epoch(s, seed, epoch):
        g = torch.Generator().manual_seed(seed * 7919 + epoch)
        perm = torch.randperm(s.N, generator=g)
        dy, dx = torch.randint(0, 9, (s.N,), generator=g), torch.randint(0, 9, (s.N,), generator=g)
        flip = torch.randint(0, 2, (s.N,), generator=g).bool()
        return [t.to(s.dev) for t in (perm, dy, dx, flip)]

    def get(s, ep, b, B):
        perm, dy, dx, flip = (t[b * B:(b + 1) * B] for t in ep)
        xp = F.pad(s.xtr[perm], (4, 4, 4, 4))
        ar = torch.arange(32, device=s.dev)
        rows, cols = dy[:, None] + ar, dx[:, None] + ar
        x = xp[torch.arange(len(perm), device=s.dev)[:, None, None], :, rows[:, :, None], cols[:, None, :]]
        x = x.permute(0, 3, 1, 2)
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
        return s.norm(x), s.ytr[perm]


class ByteData:
    """FineWeb-Edu bytes (fw_train.u8, fw_test.u8 of ../txstudy/prepare_fineweb.py) in memory maps"""

    def __init__(s, root, dev, fake=0, val="test"):
        if fake:
            r = np.random.default_rng(0)
            s.train, s.val = r.integers(0, 256, fake, dtype=np.uint8), r.integers(0, 256, fake // 4, dtype=np.uint8)
        else:
            s.train = np.memmap(os.path.join(root, "fw", "fw_train.u8"), dtype=np.uint8, mode="r")
            s.val = np.memmap(os.path.join(root, "fw", f"fw_{val}.u8"), dtype=np.uint8, mode="r")
        s.dev, s.nbytes = dev, 0

    def _get(s, src, i, ctx):
        x = torch.from_numpy(np.stack([src[j:j + ctx + 1] for j in i]).astype(np.int64))
        return x[:, :-1], x[:, 1:]

    def batch(s, seed, step, B, ctx):
        x, y = s._get(s.train, np.random.default_rng([seed, step]).integers(0, len(s.train) - ctx - 1, B), ctx)
        return x.to(s.dev), y.to(s.dev)

    def val_batches(s, n, B, ctx):
        """kept on the CPU, so that they do not count in the GPU memory of the run"""
        r = np.random.default_rng(12345)  # the same held-out batches for every run
        return [s._get(s.val, r.integers(0, len(s.val) - ctx - 1, B), ctx) for _ in range(n)]


# ---------------------------------------------------------------- models
class BasicBlock(nn.Module):
    def __init__(s, cin, cout, stride):
        super().__init__()
        s.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        s.b1 = nn.BatchNorm2d(cout)
        s.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        s.b2 = nn.BatchNorm2d(cout)
        s.sc = nn.Sequential()
        if stride != 1 or cin != cout:
            s.sc = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(s, x):
        y = F.relu(s.b1(s.c1(x)))
        return F.relu(s.b2(s.c2(y)) + s.sc(x))


class ResNet18(nn.Module):
    """the CIFAR form of ResNet-18: 3x3 stem, no max pool"""

    def __init__(s, base=64, blocks=(2, 2, 2, 2), classes=100):
        super().__init__()
        s.stem = nn.Sequential(nn.Conv2d(3, base, 3, 1, 1, bias=False), nn.BatchNorm2d(base), nn.ReLU())
        layers, cin = [], base
        for i, n in enumerate(blocks):
            cout = base * 2 ** i
            for j in range(n):
                layers.append(BasicBlock(cin, cout, 2 if (j == 0 and i > 0) else 1))
                cin = cout
        s.layers = nn.Sequential(*layers)
        s.fc = nn.Linear(cin, classes)

    def forward(s, x):
        return s.fc(s.layers(s.stem(x)).mean((2, 3)))  # global average pool; deterministic on CUDA


class TBlock(nn.Module):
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
    """byte-level GPT of ../txstudy/txstudy.py, output layer tied to the embedding"""

    def __init__(s, layers, width, heads, ctx):
        super().__init__()
        s.tok, s.pos = nn.Embedding(256, width), nn.Embedding(ctx, width)
        s.blocks = nn.ModuleList(TBlock(width, heads) for _ in range(layers))
        s.ln = nn.LayerNorm(width)
        for n, w in s.named_parameters():  # GPT-2 initialization
            if w.dim() == 2:
                nn.init.normal_(w, 0, 0.02 / math.sqrt(2 * layers) if n.endswith(("proj.weight", "out.weight")) else 0.02)
            elif n.endswith("bias"):
                nn.init.zeros_(w)

    def forward(s, x, y):
        h = s.tok(x) + s.pos(torch.arange(x.shape[1], device=x.device))
        for b in s.blocks:
            h = b(h)
        logits = s.ln(h) @ s.tok.weight.T
        return F.cross_entropy(logits.float().reshape(-1, 256), y.reshape(-1))


# ---------------------------------------------------------------- integer storage
def dtype_for(k, signed):
    """the smallest integer container for a width of k bits"""
    if signed:
        return torch.int8 if k <= 8 else torch.int16 if k <= 16 else torch.int32 if k <= 32 else torch.int64
    return torch.uint8 if k <= 8 else torch.int16 if k <= 15 else torch.int32 if k <= 31 else torch.int64


def clipk(xi, k, signed):
    return xi.clamp(-(2.0 ** (k - 1)), 2.0 ** (k - 1) - 1) if signed else xi.clamp(0, 2.0 ** k - 1)


def width_of(hi, lo, signed):
    """bits that integers between lo and hi need: two's complement, or unsigned"""
    if not signed:
        return max(1, int(hi).bit_length())
    return max(2, int(hi).bit_length() + 1, int(-lo - 1).bit_length() + 1 if lo < 0 else 0)


class Kind:
    """one kind of state (w, g, m or v) of every parameter: grid exponents, widths, integers"""

    def __init__(s, numels, q, kfix, signed, rule, rounding, tau, dev):
        n = len(numels)
        s.numel, s.q, s.kfix, s.signed, s.rule, s.rounding, s.tau = numels, q, kfix, signed, rule, rounding, tau
        s.e, s.k, s.ksum, s.cnt, s.ints = [0] * n, [2] * n, [0] * n, [0] * n, [None] * n
        s.clips = torch.zeros((), dtype=torch.int64, device=dev)

    def zeros(s, shapes, dev):
        s.ints = [torch.zeros(sh, dtype=dtype_for(2, s.signed), device=dev) for sh in shapes]

    def value(s, i):
        return s.ints[i].to(torch.float32) * 2.0 ** -s.e[i]

    def rnd(s, y, gen):
        if s.rounding == "floor":
            return torch.floor(y)
        if s.rounding == "nearest":
            return torch.floor(y + 0.5)  # half up, as in VoltGrad
        return torch.floor(y + torch.rand(y.shape, dtype=torch.float64, device=y.device, generator=gen))

    def store(s, idx, xs, gen, wts=None, refs=None, write=True):
        """round xs (the tensors of parameters idx) to their grids and widths and keep the
        integers; with write, xs are overwritten with the values kept"""
        means = torch.stack([x.detach().abs().float().mean() for x in xs]).tolist()
        for i, m in zip(idx, means):
            if m > 0 and math.isfinite(m):
                s.e[i] = s.q - 1 - math.floor(math.log2(m))  # mean |x| lands in [2^(q-1), 2^q)
        xis = [s.rnd(x.detach().double() * 2.0 ** s.e[i], gen) for i, x in zip(idx, xs)]
        ext = torch.stack([torch.stack([xi.max(), xi.min()]) for xi in xis]).tolist()
        ws = [width_of(hi, lo, s.signed) for hi, lo in ext]
        if s.rule == "dbw":
            ks = [min(w, KMAX) for w in ws]
        elif s.rule == "clip":
            ks = [s.kfix] * len(idx)
        else:
            ks = s.gate(idx, xis, ws, wts, refs)
        for j, i in enumerate(idx):
            xi, k = xis[j], ks[j]
            if k < ws[j]:
                c = clipk(xi, k, s.signed)
                s.clips += (c != xi).sum()
                xi = c
            s.ints[i] = xi.to(dtype_for(k, s.signed))
            s.k[i] = k
            s.ksum[i] += k
            s.cnt[i] += 1
            if write:
                xs[j].copy_(s.value(i))
        return xs

    def gate(s, idx, xis, ws, wts, refs):
        """sensitivity capping: the smallest width >= k-1 at which clipping loses at most a share
        tau of sum |ref| |wt| (wt = |x| and ref = x unless given), as in ../txstudy/txstudy.py"""
        wtl, tots = [], []
        for j, i in enumerate(idx):
            wt = xis[j].abs() if wts is None else wts[j].detach().double().abs()
            ref = xis[j] if refs is None else refs[j].detach().double() * 2.0 ** s.e[i]
            wtl.append(wt)
            tots.append((ref.abs() * wt).sum())
        tots = torch.stack(tots).tolist()
        start = [max(2, s.k[i] - 1) for i in idx]
        ks = [None] * len(idx)
        while True:
            cand = []
            for j in range(len(idx)):
                if ks[j] is None:
                    if start[j] >= ws[j]:
                        ks[j] = start[j]  # no clipping at this width
                    else:
                        cand += [(j, k) for k in range(start[j], min(ws[j], start[j] + 8))]
            if not cand:
                break
            errs = torch.stack([((xis[j] - clipk(xis[j], k, s.signed)).abs() * wtl[j]).sum() for j, k in cand]).tolist()
            for (j, k), err in zip(cand, errs):
                if ks[j] is None and err <= s.tau * tots[j]:
                    ks[j] = k
            for j in {j for j, _ in cand}:
                if ks[j] is None:
                    start[j] = min(ws[j], start[j] + 8)
        return [min(k, KMAX) for k in ks]

    def nbytes(s):
        return sum(t.nbytes for t in s.ints) + HEADER * len(s.ints)

    def packed_bytes(s):
        return sum((k * n + 7) // 8 for k, n in zip(s.k, s.numel)) + HEADER * len(s.ints)

    def bits(s, N):
        return sum(k * n for k, n in zip(s.k, s.numel)) / N

    def container_bits(s, N):
        return sum(t.element_size() * 8 * t.numel() for t in s.ints) / N

    def avg_bits(s, N):
        return sum(ks / max(1, c) * n for ks, c, n in zip(s.ksum, s.cnt, s.numel)) / N

    def state(s):
        return dict(e=s.e, k=s.k, ksum=s.ksum, cnt=s.cnt, clips=int(s.clips), ints=[t.cpu() for t in s.ints])

    def load(s, d, dev):
        s.e, s.k, s.ksum, s.cnt = list(d["e"]), list(d["k"]), list(d["ksum"]), list(d["cnt"])
        s.clips = torch.tensor(d["clips"], dtype=torch.int64, device=dev)
        s.ints = [t.to(dev) for t in d["ints"]]


# ---------------------------------------------------------------- training
class Trainer:
    def __init__(s, c, dev, data):
        s.c, s.dev, s.data = c, dev, data
        s.resnet = c["exp"] == "resnet"
        s.amp = bool(c["amp"]) and dev.type == "cuda"
        torch.manual_seed(c["seed"])
        if s.resnet:
            s.model = ResNet18(c["base"], tuple(int(b) for b in str(c["blocks"]).split(","))).to(dev)
            s.model = s.model.to(memory_format=torch.channels_last)
            s.nb = data.N // c["batch"]
            s.total = int(c["epochs"]) * s.nb
        else:
            s.model = GPT(c["layers"], c["width"], c["heads"], c["ctx"]).to(dev)
            s.total = int(float(c["tokens"]) // (c["batch"] * c["ctx"]))
            s.vb = None
        s.params = list(s.model.parameters())
        s.N = sum(p.numel() for p in s.params)
        s.decay = [p.dim() == 2 for p in s.params]
        s.kinds, s.opt = None, None
        rule = c["rule"]
        if rule in ("float", "bnb"):
            s.opt = s.make_opt(rule)
        else:
            kinds = "wgm" if s.resnet else "wgmv"
            q = [int(v) for v in str(c["q"]).split(",")]
            k = [int(v) for v in str(c["k"]).split(",")]
            numels = [p.numel() for p in s.params]
            s.kinds = {kd: Kind(numels, q[j], k[j], kd != "v", rule, c["rounding"], c["tau"], dev) for j, kd in enumerate(kinds)}
            for kd in kinds[2:]:
                s.kinds[kd].zeros([p.shape for p in s.params], dev)
            W = s.kinds["w"]
            W.store(list(range(len(s.params))), [p.data for p in s.params], s.gen(-1), write=False)
            W.ksum, W.cnt = [0] * len(s.params), [0] * len(s.params)
            s.kinds["g"].ints = [torch.zeros(0, dtype=torch.int8, device=dev) for _ in s.params]
            s.empty = torch.empty(0, device=dev)
            s.release()
        s.chunks, cur, size = [], [], 0
        for i, p in enumerate(s.params):  # groups of parameters stored together
            if cur and size + p.numel() > c["chunk"]:
                s.chunks.append(cur)
                cur, size = [], 0
            cur.append(i)
            size += p.numel()
        s.chunks.append(cur)
        s.step, s.upd, s.S, s.good, s.skipped = 0, 0, 2.0 ** 16 if s.amp else 1.0, 0, 0
        s.log, s.mem, s.times, s.wall, s.sessions = [], [], [], 0.0, 0
        s.lsum, s.lcnt, s.ep, s.ep_i = torch.zeros((), device=dev), 0, None, -1

    def make_opt(s, rule):
        c = s.c
        if rule == "bnb":
            import bitsandbytes as bnb
        if s.resnet:
            if rule == "bnb":
                return bnb.optim.SGD8bit(s.params, lr=c["lr"], momentum=c["momentum"], weight_decay=c["wd"])
            return torch.optim.SGD(s.params, lr=c["lr"], momentum=c["momentum"], weight_decay=c["wd"])
        groups = [{"params": [p for p, d in zip(s.params, s.decay) if d], "weight_decay": c["wd"]},
                  {"params": [p for p, d in zip(s.params, s.decay) if not d], "weight_decay": 0.0}]
        if rule == "bnb":
            return bnb.optim.AdamW8bit(groups, lr=c["lr"], betas=(B1, B2), eps=EPS)
        return torch.optim.AdamW(groups, lr=c["lr"], betas=(B1, B2), eps=EPS)

    def gen(s, step):
        g = torch.Generator(device=s.dev)
        g.manual_seed((s.c["seed"] * 1_000_003 + step + 7) % (1 << 62))
        return g

    def lr_at(s, t):
        c = s.c
        if s.resnet:
            return c["lr"] * 0.5 * (1 + math.cos(math.pi * t / s.total))
        if t < c["warmup"]:
            return c["lr"] * (t + 1) / c["warmup"]
        r = (t - c["warmup"]) / max(1, s.total - c["warmup"])
        return c["lr"] * (0.1 + 0.45 * (1 + math.cos(math.pi * r)))

    # the float32 working copy of the weights lives only during a step
    def materialize(s):
        if s.kinds is not None:
            W = s.kinds["w"]
            for i, p in enumerate(s.params):
                v = W.value(i)
                p.data = v.contiguous(memory_format=torch.channels_last) if v.dim() == 4 else v

    def release(s):
        if s.kinds is not None:
            for p in s.params:
                p.data, p.grad = s.empty, None

    def batch(s, step):
        c = s.c
        if s.resnet:
            e, b = divmod(step, s.nb)
            if e != s.ep_i:
                s.ep, s.ep_i = s.data.epoch(c["seed"], e), e
            return s.data.get(s.ep, b, c["batch"])
        return s.data.batch(c["seed"], step, c["batch"], c["ctx"])

    def loss(s, x, y):
        return F.cross_entropy(s.model(x).float(), y) if s.resnet else s.model(x, y)

    def step_once(s, x, y):
        c = s.c
        s.materialize()
        with torch.autocast(device_type=s.dev.type, dtype=torch.float16, enabled=s.amp):
            loss = s.loss(x, y)
        (loss * s.S).backward()
        grads = [p.grad for p in s.params]
        norm = torch.stack([g.float().norm() for g in grads]).norm().item() / s.S
        if not math.isfinite(norm):  # float16 overflow: halve the loss scale and skip the step
            s.S, s.good, s.skipped = s.S / 2, 0, s.skipped + 1
            for p in s.params:
                p.grad = None
            s.release()
            return loss.detach()
        mult = 1.0 / s.S
        if c.get("clip_norm") and norm > c["clip_norm"]:
            mult *= c["clip_norm"] / norm
        torch._foreach_mul_(grads, mult)
        lr = s.lr_at(s.step)
        if s.kinds is None:
            for g in s.opt.param_groups:
                g["lr"] = lr
            s.opt.step()
            s.opt.zero_grad(set_to_none=True)
        elif s.resnet:
            s.sgd_int(lr)
        else:
            s.adam_int(lr)
        s.upd += 1
        s.release()
        s.good += 1
        if s.amp and s.good % 2000 == 0:
            s.S = min(s.S * 2, 2.0 ** 24)
        return loss.detach()

    def sgd_int(s, lr):
        """torch.optim.SGD's update (g + wd w; v = mu v + g; w -= lr v) on stored g, v and w"""
        c, K, gen = s.c, s.kinds, s.gen(s.step)
        for idx in s.chunks:
            ps = [s.params[i] for i in idx]
            gs = [p.grad.add_(p.data, alpha=c["wd"]) for p in ps]
            K["g"].store(idx, gs, gen)
            vs = [K["m"].value(i).mul_(c["momentum"]).add_(g) for i, g in zip(idx, gs)]
            K["m"].store(idx, vs, gen)
            steps = [v * lr for v in vs]
            # weights: clipping error is weighed by |v|, against the progress of this step
            K["w"].store(idx, [p.data - st for p, st in zip(ps, steps)], gen, wts=vs, refs=steps, write=False)

    def adam_int(s, lr):
        """AdamW (decoupled decay on matrices) on stored g, m, v and w, as in ../txstudy/txstudy.py"""
        c, K, gen = s.c, s.kinds, s.gen(s.step)
        t = s.upd + 1
        c1, c2 = 1 - B1 ** t, 1 - B2 ** t
        for idx in s.chunks:
            ps = [s.params[i] for i in idx]
            gs = [p.grad for p in ps]
            K["g"].store(idx, gs, gen)
            ms = [K["m"].value(i).mul_(B1).add_(g, alpha=1 - B1) for i, g in zip(idx, gs)]
            vs = [K["v"].value(i).mul_(B2).addcmul_(g, g, value=1 - B2) for i, g in zip(idx, gs)]
            K["m"].store(idx, ms, gen)
            K["v"].store(idx, vs, gen)
            ws, steps = [], []
            for i, p, m, v in zip(idx, ps, ms, vs):
                # a stored v of 0 only says that v is below one unit of its grid; never divide by less
                vd = v.clamp(min=2.0 ** -K["v"].e[i])
                st = (m / c1).div_((vd / c2).sqrt_().add_(EPS)).mul_(lr)
                if s.decay[i]:
                    st.add_(p.data, alpha=lr * c["wd"])
                steps.append(st)
                ws.append(p.data - st)
            K["w"].store(idx, ws, gen, wts=ms, refs=steps, write=False)

    @torch.no_grad()
    def evaluate(s):
        c = s.c
        s.materialize()
        s.model.eval()
        with torch.autocast(device_type=s.dev.type, dtype=torch.float16, enabled=s.amp):
            if s.resnet:
                correct, lsum = torch.zeros((), device=s.dev), torch.zeros((), device=s.dev)
                n = s.data.xte.shape[0]
                for i in range(0, n, 500):
                    out = s.model(s.data.norm(s.data.xte[i:i + 500])).float()
                    yb = s.data.yte[i:i + 500]
                    correct += (out.argmax(1) == yb).sum()
                    lsum += F.cross_entropy(out, yb, reduction="sum")
                r = {"test_acc": correct.item() / n, "test_loss": lsum.item() / n}
            else:
                if s.vb is None:
                    s.vb = s.data.val_batches(c["eval_batches"], c["batch"], c["ctx"])
                v = float(np.mean([s.model(x.to(s.dev), y.to(s.dev)).item() for x, y in s.vb]))
                r = {"val": v, "val_bits_per_byte": v / math.log(2)}
        s.model.train()
        s.release()
        return r

    # ---------------- accounting
    def opt_tensors(s):
        out = []
        for st in s.opt.state.values():
            out += [v for v in st.values() if torch.is_tensor(v)]
        return out

    def state_bytes(s):
        """bytes of the training state kept between steps (the gradient is not kept)"""
        if s.kinds is not None:
            return {kd: K.nbytes() for kd, K in s.kinds.items() if kd != "g"}
        return {"w": sum(p.numel() * p.element_size() for p in s.params),
                "opt": sum(t.numel() * t.element_size() for t in s.opt_tensors())}

    def bits(s):
        N = s.N
        if s.kinds is not None:
            return {"now": {kd: K.bits(N) for kd, K in s.kinds.items()},
                    "avg": {kd: K.avg_bits(N) for kd, K in s.kinds.items()},
                    "container": {kd: K.container_bits(N) for kd, K in s.kinds.items() if kd != "g"}}
        b = {"w": 32.0, "opt": 8 * sum(t.numel() * t.element_size() for t in s.opt_tensors()) / N}
        return {"now": b, "avg": b, "container": b}

    def digest(s):
        h = hashlib.sha256()
        add = lambda t: h.update(t.detach().cpu().contiguous().numpy().tobytes())
        if s.kinds is not None:
            for kd in sorted(s.kinds):
                K = s.kinds[kd]
                h.update(json.dumps([K.e, K.k]).encode())
                for t in K.ints:
                    add(t)
        else:
            for p in s.params:
                add(p)
            for t in s.opt_tensors():
                add(t)
        for b in s.model.buffers():
            add(b)
        h.update(repr(s.S).encode())
        return h.hexdigest()

    # ---------------- checkpoints
    def save(s, path, wall):
        d = dict(version=1, cfg=s.c, step=s.step, upd=s.upd, S=s.S, good=s.good, skipped=s.skipped, log=s.log,
                 mem=s.mem, times=s.times, wall=wall, sessions=s.sessions, lsum=float(s.lsum), lcnt=s.lcnt,
                 buffers={n: b.cpu() for n, b in s.model.named_buffers()})
        if s.kinds is not None:
            d["kinds"] = {kd: K.state() for kd, K in s.kinds.items()}
        else:
            d["params"] = [p.detach().cpu() for p in s.params]
            d["opt"] = s.opt.state_dict()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(d, path + ".tmp")
        os.replace(path + ".tmp", path)
        with open(path[:-3] + ".json", "w") as f:
            json.dump({"step": s.step, "total": s.total, "wall": wall}, f)

    def load(s, path):
        d = torch.load(path, map_location=s.dev, weights_only=False)
        for k in ("step", "upd", "S", "good", "skipped", "log", "mem", "times", "wall", "sessions", "lcnt"):
            setattr(s, k, d[k])
        s.lsum = torch.tensor(d["lsum"], device=s.dev)
        bufs = dict(s.model.named_buffers())
        for n, b in d["buffers"].items():
            bufs[n].copy_(b)
        if s.kinds is not None:
            for kd, K in s.kinds.items():
                K.load(d["kinds"][kd], s.dev)
        else:
            with torch.no_grad():
                for p, v in zip(s.params, d["params"]):
                    p.copy_(v)
            s.opt.load_state_dict(d["opt"])


def mem_windows(total, win):
    starts = sorted({max(5, int(0.1 * total)), int(0.9 * total)})
    return [w for w in starts if w + win <= total]


def train(c, out, data_dir, deadline=None, stop_at=None, quiet=False):
    """one run; returns 'done', 'paused' (deadline) or 'stopped' (stop_at)"""
    name = c["name"]
    res, ck = os.path.join(out, "results", name + ".json"), os.path.join(out, "ckpt", name + ".pt")
    if os.path.exists(res):
        return "done"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda" and not torch.are_deterministic_algorithms_enabled():
        torch.backends.cudnn.benchmark = True
    data = CifarData(data_dir, dev, c["fake"]) if c["exp"] == "resnet" else ByteData(data_dir, dev, c["fake"], c["val"])
    tr = Trainer(c, dev, data)
    if os.path.exists(ck):
        tr.load(ck)
        if not quiet:
            print(f"{name}: resumed at step {tr.step} of {tr.total}", flush=True)
    tr.sessions += 1
    wall0, t0 = tr.wall, time.time()
    wall = lambda: wall0 + time.time() - t0
    cuda = dev.type == "cuda"
    wins, win = mem_windows(tr.total, c["memwin"]), None
    last_ck = last_t = time.time()
    last_step = tr.step
    while tr.step < tr.total:
        if stop_at is not None and tr.step == stop_at:
            tr.save(ck, wall())
            return "stopped"
        if deadline and time.time() > deadline:
            tr.save(ck, wall())
            if not quiet:
                print(f"{name}: paused at step {tr.step} of {tr.total}", flush=True)
            return "paused"
        done_w = {m["window"] for m in tr.mem}
        todo = [w for w in wins if w not in done_w]
        if cuda and win is None and todo and tr.step >= todo[0] and tr.step + c["memwin"] <= tr.total:
            torch.cuda.synchronize()
            win = (todo[0], tr.step, torch.cuda.memory_allocated())
            torch.cuda.reset_peak_memory_stats()
        x, y = tr.batch(tr.step)
        tr.lsum += tr.step_once(x, y).float()
        tr.lcnt += 1
        tr.step += 1
        if win is not None and tr.step == win[1] + c["memwin"]:
            torch.cuda.synchronize()
            tr.mem.append({"window": win[0], "step": win[1], "resident": win[2], "peak": torch.cuda.max_memory_allocated(),
                           "state": tr.state_bytes(), "data_bytes": data.nbytes})
            win = None
        if tr.step % c["log_every"] == 0 or tr.step == tr.total:
            if cuda:
                torch.cuda.synchronize()
            now = time.time()
            if tr.step > last_step:
                tr.times.append((now - last_t) / (tr.step - last_step))
            rec = {"step": tr.step, "loss": float(tr.lsum) / max(1, tr.lcnt), "lr": tr.lr_at(tr.step - 1), "scale": tr.S,
                   "sec": round(wall(), 1), "bits": {k: round(v, 3) for k, v in tr.bits()["now"].items()}}
            tr.lsum.zero_()
            tr.lcnt = 0
            due = tr.step == tr.total or (tr.step % (c["eval_every"] * tr.nb) == 0 if tr.resnet else tr.step % c["eval_every"] == 0)
            if due:
                rec.update(tr.evaluate())
            tr.log.append(rec)
            if not quiet:
                print(json.dumps(rec), flush=True)
            last_t, last_step = time.time(), tr.step
        if time.time() - last_ck > c["ckpt_minutes"] * 60:
            tr.save(ck, wall())
            last_ck = last_t = time.time()
            last_step = tr.step
    fin = tr.log[-1]
    b = tr.bits()
    r = dict(name=name, exp=c["exp"], method=c["method"], rule=c["rule"], rounding=c["rounding"], seed=c["seed"], cfg=c,
             params=tr.N, steps=tr.total, updates=tr.upd, skipped_steps=tr.skipped, final=fin,
             metric=fin.get("test_acc", fin.get("val_bits_per_byte")),
             metric_name="test_acc" if tr.resnet else "val_bits_per_byte",
             bits_final=b["now"], bits_avg=b["avg"], container_bits=b["container"], state_bytes=tr.state_bytes(),
             packed_bytes={kd: K.packed_bytes() for kd, K in tr.kinds.items() if kd != "g"} if tr.kinds else None,
             clips={kd: int(K.clips) for kd, K in tr.kinds.items()} if tr.kinds else None,
             mem=tr.mem, step_sec_median=statistics.median(tr.times) if tr.times else None, times=tr.times,
             wall_sec=wall(), sessions=tr.sessions, state_sha256=tr.digest(), log=tr.log,
             env=dict(torch=torch.__version__, python=platform.python_version(),
                      device=torch.cuda.get_device_name() if cuda else platform.processor() or "cpu",
                      bitsandbytes=_bnb_version(), deterministic=torch.are_deterministic_algorithms_enabled(),
                      jobs_on_gpu_at_start=int(os.environ.get("GS_COHOST", "1")), per_gpu=int(os.environ.get("GS_PER_GPU", "1"))))
    os.makedirs(os.path.dirname(res), exist_ok=True)
    with open(res + ".tmp", "w") as f:
        json.dump(r, f)
    os.replace(res + ".tmp", res)
    for p in (ck, ck[:-3] + ".json"):
        if os.path.exists(p):
            os.remove(p)
    if not quiet:
        print(f"RESULT {name} {r['metric_name']} {r['metric']:.4f} state bytes {sum(r['state_bytes'].values())}", flush=True)
    return "done"


def _bnb_version():
    try:
        import bitsandbytes
        return bitsandbytes.__version__
    except Exception:
        return None


# ---------------------------------------------------------------- commands
def prepare(data_dir, exps=("resnet", "tx")):
    if "resnet" in exps:
        import torchvision
        for train in (True, False):
            torchvision.datasets.CIFAR100(os.path.join(data_dir, "cifar"), train=train, download=True)
    if "tx" in exps:
        fw = os.path.join(data_dir, "fw")
        if not os.path.exists(os.path.join(fw, "OK")):
            from huggingface_hub import hf_hub_download
            src = hf_hub_download("HuggingFaceFW/fineweb-edu", "sample/10BT/013_00000.parquet", repo_type="dataset",
                                  local_dir=os.path.join(data_dir, "hf"))
            sys.path.insert(0, os.path.join(HERE, "..", "txstudy"))
            import prepare_fineweb
            try:
                prepare_fineweb.main(src, fw)
            except SystemExit as e:
                if e.code:
                    raise RuntimeError("the FineWeb-Edu files differ from the paper's (sha256); not using them")
            open(os.path.join(fw, "OK"), "w").close()
            os.remove(src)


def import_previous(out):
    """copies results and newer checkpoints from earlier Kaggle versions added as inputs"""
    found = []
    for root, dirs, _ in os.walk("/kaggle/input"):
        if root.count(os.sep) > 6:
            dirs[:] = []
            continue
        if os.path.basename(root) == "gpustudy" and os.path.abspath(root) != os.path.abspath(out):
            found.append(root)
            dirs[:] = []
    n = 0
    for src in found:
        for f in glob.glob(os.path.join(src, "results", "*.json")):
            dst = os.path.join(out, "results", os.path.basename(f))
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy(f, dst)
                n += 1
        for f in glob.glob(os.path.join(src, "ckpt", "*.json")):
            name = os.path.basename(f)[:-5]
            if os.path.exists(os.path.join(out, "results", name + ".json")) or not os.path.exists(f[:-5] + ".pt"):
                continue
            dst = os.path.join(out, "ckpt", name + ".json")
            step = json.load(open(f))["step"]
            if not os.path.exists(dst) or json.load(open(dst))["step"] < step:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy(f[:-5] + ".pt", dst[:-5] + ".pt")
                shutil.copy(f, dst)
                n += 1
    if found:
        print(f"copied {n} results and checkpoints from {', '.join(found)}", flush=True)


def status(out, quiet=False):
    rows = []
    for e, m, s in PLAN:
        name = f"{e}-{m}-s{s}"
        res, ckj = os.path.join(out, "results", name + ".json"), os.path.join(out, "ckpt", name + ".json")
        if os.path.exists(res):
            r = json.load(open(res))
            rows.append((name, "done", f"{r['metric_name']} {r['metric']:.4f}, {r['wall_sec'] / 3600:.2f} h"))
        elif os.path.exists(ckj):
            j = json.load(open(ckj))
            rows.append((name, "part", f"step {j['step']} of {j['total']}, {j['wall'] / 3600:.2f} h so far"))
        else:
            rows.append((name, "-", ""))
    if not quiet:
        for r in rows:
            print(f"{r[0]:22s} {r[1]:5s} {r[2]}")
        print(f"{sum(r[1] == 'done' for r in rows)} of {len(rows)} runs done")
    return rows


# hours per run on one T4 with the GPU to itself (from `bench` on a Colab T4), and the GPU memory
# a run of each experiment takes, with PyTorch's cache and the CUDA context
EST_HOURS = {("resnet", "float"): 0.74, ("resnet", "dbw"): 1.85, ("resnet", "floor"): 1.55, ("resnet", "stoch"): 1.76,
             ("resnet", "cap"): 3.08, ("resnet", "clip"): 2.01, ("resnet", "sgd8"): 0.87, ("tx", "float"): 1.57,
             ("tx", "dbw"): 1.94, ("tx", "cap"): 2.31, ("tx", "clip"): 1.95, ("tx", "adam8"): 1.59}
EST_GB = {"resnet": 1.2, "tx": 5.0}


def remaining_hours(out, e, m, s):
    j = os.path.join(out, "ckpt", f"{e}-{m}-s{s}.json")
    done = json.load(open(j))["step"] / json.load(open(j))["total"] if os.path.exists(j) else 0.0
    return EST_HOURS[(e, m)] * (1 - done)


def queue(a):
    """runs the plan with up to --per_gpu jobs on each GPU where their memory fits, never more jobs than
    CPU cores; seed 1 first, and within a seed the job with the least time left first. All jobs are known
    at the start and none arrive later, so this order is already shortest-remaining-first and no running
    job is ever interrupted; at the deadline every job checkpoints and resumes in the next session."""
    out, gpus = a.out, [g for g in a.gpus.split(",") if g != ""]
    deadline = time.time() + a.hours * 3600
    import_previous(out)
    only = set(a.only.split(",")) if a.only else None
    plan = [(e, m, s) for e, m, s in PLAN if (only is None or e in only or m in only or f"{e}-{m}" in only)
            and not os.path.exists(os.path.join(out, "results", f"{e}-{m}-s{s}.json"))]
    plan.sort(key=lambda r: (r[2], remaining_hours(out, *r)))
    prepare(a.data, sorted({e for e, _, _ in plan if not EXPS[e]["fake"]}))
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    gb = {g: torch.cuda.get_device_properties(int(g)).total_memory / 2 ** 30 if torch.cuda.is_available() else 15.0 for g in gpus}
    cores = a.max_jobs or max(1, os.cpu_count() or 1)
    slots = min(a.per_gpu * len(gpus), cores)
    running, failed, beat = [], [], time.time()  # running: (gpu, process, name, exp, log file)
    print(f"{len(plan)} runs to do on GPUs {gpus}, up to {a.per_gpu} per GPU and {slots} at once ({cores} CPU cores); "
          f"stopping by {time.strftime('%H:%M', time.localtime(deadline))}", flush=True)
    while True:
        for job in list(running):
            g, pr, name, e, lf = job
            if pr.poll() is not None:
                running.remove(job)
                lf.close()
                code = pr.returncode
                msg = "done" if code == 0 else "paused, resumes next session" if code == PAUSED else f"FAILED (exit {code})"
                print(f"{time.strftime('%H:%M')} GPU {g} {name}: {msg}", flush=True)
                if code not in (0, PAUSED):
                    failed.append(name)
                    print("".join(open(lf.name).readlines()[-15:]), flush=True)
        while plan and len(running) < slots and deadline - time.time() > a.min_start * 60:
            e, m, s = plan[0]
            use = {g: [j for j in running if j[0] == g] for g in gpus}
            free = [g for g in gpus if len(use[g]) < a.per_gpu and
                    gb[g] - sum(EST_GB[j[3]] for j in use[g]) >= EST_GB[e]]
            if not free:
                break
            g = min(free, key=lambda g: (sum(EST_GB[j[3]] for j in use[g]), len(use[g])))  # the emptier GPU
            plan.pop(0)
            name = f"{e}-{m}-s{s}"
            lf = open(os.path.join(out, "logs", name + ".log"), "a")
            cmd = [sys.executable, os.path.abspath(__file__), "run", "--exp", e, "--method", m, "--seed", str(s),
                   "--out", out, "--data", a.data, "--deadline", str(deadline)]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, GS_COHOST=str(len(use[g]) + 1), GS_PER_GPU=str(a.per_gpu),
                       GS_THREADS=str(max(1, (os.cpu_count() or 1) // slots)))
            running.append((g, subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env), name, e, lf))
            print(f"{time.strftime('%H:%M')} GPU {g} {name}: started ({len(use[g]) + 1} on this GPU)", flush=True)
        if not running:
            break
        if time.time() - beat > 600:  # every 10 minutes, the last line of each run's log
            beat = time.time()
            for g, _, name, _, lf in running:
                lines = open(lf.name).read().strip().splitlines()
                print(f"  GPU {g} {name}: {lines[-1][:160] if lines else ''}", flush=True)
        time.sleep(15)
    status(out)
    if failed:
        print("failed this session:", ", ".join(failed))
    left = [1 for e, m, s in PLAN if (only is None or e in only or m in only or f"{e}-{m}" in only)
            and not os.path.exists(os.path.join(out, "results", f"{e}-{m}-s{s}.json"))]
    if left:
        print(f"{len(left)} runs not finished: keep this session's output and run the queue again in a new session.")


def cotest(a):
    """throughput of jobs alone and two at a time on one GPU (synthetic data, full size)"""
    base = os.path.join(a.out, "cotest")
    shutil.rmtree(base, ignore_errors=True)
    steps = a.steps
    env = dict(os.environ, GS_THREADS=str(max(1, (os.cpu_count() or 2) // 2)))  # the CPU split as in the queue

    def job(exp, method, tag):
        full = EXPS[exp]
        over = (f"fake={full['batch'] * steps} epochs=1" if exp == "resnet"
                else f"fake=2000000 tokens={full['batch'] * full['ctx'] * steps}")
        return [sys.executable, os.path.abspath(__file__), "run", "--exp", exp, "--method", method, "--seed", "1",
                "--out", base, "--tag", tag, "--set", *over.split(), "log_every=5", "memwin=5", "eval_every=1000000000", "eval_batches=2"]

    def step_sec(exp, method, tag):
        r = json.load(open(os.path.join(base, "results", f"{exp}-{method}-s1-{tag}.json")))
        return statistics.median(r["times"][1:] or r["times"])

    pairs = [(("resnet", "dbw"), ("resnet", "dbw")), (("resnet", "cap"), ("tx", "float")),
             (("tx", "dbw"), ("tx", "dbw")), (("resnet", "float"), ("resnet", "float"))]
    alone = {}
    print(f"co-run test, {steps} steps a job: 6 jobs alone, then 4 pairs together (about 10 minutes on a T4)", flush=True)
    for pair in pairs:
        for j in pair:
            if j not in alone:
                subprocess.run(job(*j, "alone"), check=True, stdout=subprocess.DEVNULL, env=env)
                alone[j] = step_sec(*j, "alone")
                print(f"  alone: {'-'.join(j):13s} {alone[j] * 1000:5.0f} ms/step", flush=True)
    for i, (x, y) in enumerate(pairs):
        ps = [subprocess.Popen(job(*j, f"co{i}{k}"), stdout=subprocess.DEVNULL, env=env) for k, j in enumerate((x, y))]
        for p in ps:
            if p.wait():
                raise RuntimeError("a co-run job failed")
        sx, sy = step_sec(*x, f"co{i}0"), step_sec(*y, f"co{i}1")
        gain = alone[x] / sx + alone[y] / sy  # work done per second, relative to one job alone
        print(f"{'-'.join(x):13s} + {'-'.join(y):13s}  alone {alone[x] * 1000:5.0f} / {alone[y] * 1000:5.0f} ms/step  "
              f"together {sx * 1000:5.0f} / {sy * 1000:5.0f} ms/step  throughput x{gain:.2f}", flush=True)
    print("x1.00 means no gain from sharing a GPU; x2.00 means two jobs run as fast as one alone")
    shutil.rmtree(base, ignore_errors=True)


def summary(out):
    rs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(out, "results", "*.json")))]
    rs = [r for r in rs if r["name"] == f"{r['exp']}-{r['method']}-s{r['seed']}"]  # plan runs only
    groups = {}
    for r in rs:
        groups.setdefault((r["exp"], r["method"]), []).append(r)
    ms = lambda v: (statistics.mean(v), statistics.stdev(v) if len(v) > 1 else 0.0)
    rows = []
    for (e, m), g in sorted(groups.items()):
        met = ms([r["metric"] for r in g])
        sb = ms([sum(r["state_bytes"].values()) / r["params"] for r in g])
        peak = [max(x["peak"] for x in r["mem"]) for r in g if r["mem"]]
        rows.append(dict(exp=e, method=m, seeds=len(g), metric=g[0]["metric_name"], mean=met[0], sd=met[1],
                         state_bytes_per_param=sb[0], bits_avg=sum(v for k, v in g[0]["bits_avg"].items() if k != "g"),
                         peak_mib=statistics.mean(peak) / 2 ** 20 if peak else None,
                         step_sec=statistics.mean(r["step_sec_median"] or 0 for r in g), gpu_hours=sum(r["wall_sec"] for r in g) / 3600))
    if rows:
        import csv
        with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        pk = f"{r['peak_mib']:.0f} MiB" if r["peak_mib"] else "-"
        print(f"{r['exp']:6s} {r['method']:6s} n={r['seeds']} {r['metric']} {r['mean']:.4f} +- {r['sd']:.4f}  "
              f"state {r['state_bytes_per_param']:.2f} B/param  peak {pk}  {r['step_sec'] * 1000:.0f} ms/step")
    return rows


def short(out):
    """one line for each tagged run (the short checks): metric, state, peak memory, speed"""
    for f in sorted(glob.glob(os.path.join(out, "results", "*.json"))):
        r = json.load(open(f))
        if r["name"] == f"{r['exp']}-{r['method']}-s{r['seed']}":
            continue
        pk = f"{max(m['peak'] for m in r['mem']) / 2 ** 20:5.0f} MiB" if r["mem"] else "    -    "
        bits = " ".join(f"{k}{v:.1f}" for k, v in r["bits_avg"].items())
        print(f"{r['name']:28s} {r['metric_name']} {r['metric']:.4f}  state {sum(r['state_bytes'].values()) / r['params']:.2f} B/param  "
              f"peak {pk}  {r['step_sec_median'] * 1000:5.0f} ms/step  skipped {r['skipped_steps']}  bits {bits}")


TINY = {"resnet": dict(base=8, blocks="1,1,1,1", batch=32, epochs=2, eval_every=1, log_every=4, fake=256, chunk=3000),
        "tx": dict(layers=2, width=32, heads=2, ctx=32, batch=8, tokens=8 * 32 * 16, warmup=3, eval_every=8,
                   eval_batches=2, log_every=4, fake=200_000, chunk=3000)}


def storage_checks():
    """dbw keeps every rounded value, clip and cap stay within their rules, containers fit"""
    g = torch.Generator().manual_seed(0)
    ok = True
    for rounding in ("floor", "nearest", "stoch"):
        for rule in ("dbw", "clip", "cap"):
            xs = [torch.randn(s, generator=g) * 10.0 ** float(torch.randint(-6, 3, (1,), generator=g)) for s in (1000, 37, 5000)]
            xs[1][0] = 1e3 * xs[1].abs().max()  # one outlier
            K = Kind([x.numel() for x in xs], 8, 10, True, rule, rounding, 0.05, torch.device("cpu"))
            K.zeros([x.shape for x in xs], torch.device("cpu"))
            ref = [x.clone() for x in xs]
            K.store(list(range(3)), xs, torch.Generator().manual_seed(1))
            for i, x in enumerate(ref):
                xi = (x.double() * 2.0 ** K.e[i])
                lo, hi = torch.floor(xi), torch.floor(xi) + 1
                kept = K.ints[i].double()
                top = 2.0 ** (8 * K.ints[i].element_size() - 1)
                fits = bool(K.k[i] <= 8 * K.ints[i].element_size() and kept.min() >= -top and kept.max() < top)
                if rule == "dbw":
                    exact = {"floor": torch.equal(kept, lo), "nearest": torch.equal(kept, torch.floor(xi + 0.5)),
                             "stoch": bool(((kept == lo) | (kept == hi)).all())}[rounding]
                    good = exact
                elif rule == "clip":
                    good = K.k[i] == 10 and kept.max() <= 511 and kept.min() >= -512
                else:
                    full = K.rnd(xi, torch.Generator().manual_seed(1)) if rounding != "stoch" else kept
                    err = ((full - kept).abs() * full.abs()).sum() if rounding != "stoch" else torch.zeros(())
                    good = bool(err <= 0.05 * (full * full).sum() + 1e-9)
                ok &= bool(good and fits)
                if not (good and fits):
                    print(f"  storage check FAILED: {rule} {rounding} tensor {i} width {K.k[i]}")
    print("storage checks:", "passed" if ok else "FAILED", flush=True)
    return ok


def selftest(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        torch.backends.cuda.enable_flash_sdp(False)  # the plain attention kernels repeat exactly
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    print(f"self-test on {torch.cuda.get_device_name() if dev.type == 'cuda' else 'CPU'}, torch {torch.__version__}", flush=True)
    ok = storage_checks()
    base = os.path.join(a.out, "selftest")
    shutil.rmtree(base, ignore_errors=True)
    have_bnb = dev.type == "cuda" and _bnb_version() is not None
    for exp in ("resnet", "tx"):
        for method, (rule, _) in METHODS[exp].items():
            if rule == "bnb" and not have_bnb:
                print(f"  {exp:6s} {method:6s} skipped (needs bitsandbytes and a GPU)")
                continue
            c = make_cfg(exp, method, 1, TINY[exp])
            dig = {}
            for run in ("straight", "repeat", "resumed"):
                out = os.path.join(base, run)
                if run == "resumed":
                    assert train(c, out, a.data, stop_at=7, quiet=True) == "stopped"
                train(c, out, a.data, quiet=True)
                r = json.load(open(os.path.join(out, "results", c["name"] + ".json")))
                dig[run] = (r["state_sha256"], r["metric"], r["sessions"])
            rep = dig["straight"][:2] == dig["repeat"][:2]
            res = dig["straight"][:2] == dig["resumed"][:2] and dig["resumed"][2] == 2
            if rep:
                ok &= res
                verdict = "identical" if res else "DIFFERS"
            else:  # the GPU does not repeat this method exactly, so a resume cannot be judged bit for bit
                verdict = f"not judged, metric {dig['resumed'][1]:.4f}"
            print(f"  {exp:6s} {method:6s} metric {dig['straight'][1]:.4f}  repeat {'identical' if rep else 'differs'}  "
                  f"stop and resume {verdict}", flush=True)
    shutil.rmtree(base, ignore_errors=True)
    print("SELF-TEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


def bench(a):
    """times each method at full size on synthetic data; projects hours per run and for the plan"""
    base = os.path.join(a.out, "bench")
    shutil.rmtree(base, ignore_errors=True)
    have_bnb = _bnb_version() is not None
    est = {}
    steps = a.steps
    for exp in ("resnet", "tx"):
        full = make_cfg(exp, "float", 1)
        T = full["epochs"] * (50000 // full["batch"]) if exp == "resnet" else int(full["tokens"] // (full["batch"] * full["ctx"]))
        for method, (rule, _) in METHODS[exp].items():
            if rule == "bnb" and not have_bnb:
                continue
            over = dict(log_every=5, memwin=5, eval_every=10 ** 9, eval_batches=2)
            over.update(dict(fake=full["batch"] * steps, epochs=1) if exp == "resnet" else dict(fake=2_000_000, tokens=full["batch"] * full["ctx"] * steps))
            c = make_cfg(exp, method, 1, over)
            train(c, base, a.data, quiet=True)
            r = json.load(open(os.path.join(base, "results", c["name"] + ".json")))
            sec = statistics.median(r["times"][1:] or r["times"])  # the first interval holds the warm-up
            est[(exp, method)] = sec * T / 3600 * 1.03  # evaluations add about 3 %
            peak = f"{max(m['peak'] for m in r['mem']) / 2 ** 20:6.0f} MiB" if r["mem"] else "  (GPU only)"
            print(f"{exp:6s} {method:6s} {sec * 1000:7.1f} ms/step  {est[(exp, method)]:5.2f} h per run  "
                  f"peak {peak}  state {sum(r['state_bytes'].values()) / r['params']:.2f} B/param", flush=True)
    tot = sum(est.get((e, m), 0) for e, m, _ in PLAN)
    miss = [f"{e}-{m}" for e, m, _ in PLAN if (e, m) not in est]
    print(f"whole plan: {tot:.0f} GPU-hours" + (f" (without {', '.join(sorted(set(miss)))})" if miss else ""))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("selftest", "bench", "cotest", "prepare", "queue", "run", "status", "summary", "short"):
        q = sub.add_parser(name)
        q.add_argument("--out", default=default_out())
        q.add_argument("--data", default="/tmp/gpustudy-data")
        if name == "queue":
            q.add_argument("--gpus", default=",".join(str(i) for i in range(max(1, torch.cuda.device_count()))))
            q.add_argument("--hours", type=float, default=11.0, help="stop starting and checkpoint after this long")
            q.add_argument("--min_start", type=float, default=10.0, help="minutes left below which no run starts")
            q.add_argument("--only", default="", help="comma list of experiments, methods or both, e.g. resnet, dbw,float or resnet-float")
            q.add_argument("--per_gpu", type=int, default=2, help="most jobs that share one GPU")
            q.add_argument("--max_jobs", type=int, default=0, help="most jobs at once (default: the CPU cores)")
        if name in ("bench", "cotest"):
            q.add_argument("--steps", type=int, default=60)
        if name == "run":
            q.add_argument("--exp", required=True, choices=list(EXPS))
            q.add_argument("--method", required=True)
            q.add_argument("--seed", type=int, default=1)
            q.add_argument("--deadline", type=float, default=None, help="unix time at which to checkpoint and stop")
            q.add_argument("--set", nargs="*", default=[], help="key=value changes to the configuration")
            q.add_argument("--tag", default="", help="name suffix; given automatically when --set is used")
    a = p.parse_args()
    if a.cmd == "selftest":
        sys.exit(selftest(a))
    if a.cmd == "bench":
        return bench(a)
    if a.cmd == "cotest":
        return cotest(a)
    if a.cmd == "prepare":
        return prepare(a.data)
    if a.cmd == "queue":
        return queue(a)
    if a.cmd == "status":
        return status(a.out)
    if a.cmd == "summary":
        return summary(a.out)
    if a.cmd == "short":
        return short(a.out)
    over = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        over[k] = {"true": True, "false": False}.get(v.lower(), v)
        if isinstance(over[k], str):
            try:
                over[k] = int(v) if v.lstrip("-").isdigit() else float(v) if k not in ("q", "k", "blocks") else v
            except ValueError:
                pass
    tag = a.tag or ("custom" + hashlib.sha1(json.dumps(over, sort_keys=True).encode()).hexdigest()[:6] if over else "")
    if a.method not in METHODS[a.exp]:
        sys.exit(f"--method for {a.exp} is one of {', '.join(METHODS[a.exp])}")
    if os.environ.get("GS_THREADS"):  # a share of the CPU cores, when several jobs run at once
        torch.set_num_threads(int(os.environ["GS_THREADS"]))
    c = make_cfg(a.exp, a.method, a.seed, over, tag)
    if not c["fake"]:
        prepare(a.data, [a.exp])
    st = train(c, a.out, a.data, deadline=a.deadline)
    sys.exit(0 if st == "done" else PAUSED)


if __name__ == "__main__":
    main()
