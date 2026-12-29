"""itx.py: a small byte-level transformer trained entirely in integer arithmetic.

--mode int: every number in the forward pass, the backward pass and the Adam update is an
integer with a per-tensor power-of-two scale (value = integer * 2^-e). Matrix products run in
float64 registers, which hold every integer below 2^53 exactly; each product checks that bound
first, so the results equal those of 64-bit integer arithmetic (as experiments/cnnstudy/cnn.c
does). Rescaling is a shift with rounding (stochastic for stored values, nearest otherwise).
Nonlinear parts are integer too:
  ReLU               sign test
  RMSNorm            integer square root (exact, math.isqrt semantics) and integer division
  softmax, loss grad base-2 exponent: integer part by shifts, fraction from a 65536-entry table
  Adam               fixed-point beta constants, integer inverse square root, integer lr
  gradient clipping  exact norm in Python integers
Only the reported loss is computed in float64, from the model's integer logits.

--mode float: the same architecture in float32 (the baseline), or float64 with --dtype float64
(used by the tests).

Stored tensors (weights, gradient, Adam m and v, and every activation kept for the backward pass)
take a width set by --rule: dbw (whatever the values need, never clips), clip (fixed widths),
cap (sensitivity capping: the smallest width at which clipping loses at most a share tau of what
the tensor carries; the rule of cnn.c). Backward errors and the residual stream are transient and
are kept on a relative grid of --qd and --qr bits without clipping.
"""
import argparse
import json
import math
import os
import sys
import time

if __name__ == "__main__":  # BLAS threads must be set before numpy loads
    for j, s in enumerate(sys.argv):
        if s == "--threads" and j + 1 < len(sys.argv) and sys.argv[j + 1] != "0":
            for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
                os.environ[v] = sys.argv[j + 1]
import numpy as np


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", help="uint8 file of training bytes")
    p.add_argument("--val", help="uint8 file of held-out bytes")
    p.add_argument("--out", default="itx.jsonl")
    p.add_argument("--name", default="run")
    p.add_argument("--mode", default="int", choices=["int", "float"])
    p.add_argument("--dtype", default="float32", choices=["float32", "float64"], help="float mode only")
    p.add_argument("--rule", default="dbw", choices=["dbw", "clip", "cap"])
    p.add_argument("--q", default="10,6,6,10", help="relative bits of weights, gradient, m, v")
    p.add_argument("--qa", type=int, default=8, help="relative bits of stored activations")
    p.add_argument("--qd", type=int, default=8, help="relative bits of backward errors entering products")
    p.add_argument("--qr", type=int, default=16, help="relative bits of the residual stream (both directions)")
    p.add_argument("--k", default="12,10,8,11", help="fixed widths for --rule clip (w, g, m, v)")
    p.add_argument("--ka", type=int, default=9, help="fixed width of activations for --rule clip")
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--taua", type=float, default=0.05)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--ctx", type=int, default=256)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--tokens", type=float, default=10e6)
    p.add_argument("--lr", type=float, default=8e-3)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--eval_every", type=int, default=200)
    p.add_argument("--eval_batches", type=int, default=40)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--threads", type=int, default=0)
    return p.parse_args(argv)


A = None          # arguments
INT = True        # integer mode
DT = np.float64   # array type: float64 holds the integers; float32 or float64 in float mode
RNG = None        # rounding randomness
STOCH = True      # stochastic rounding of stored values (off in evaluation)
LIM = 2.0 ** 53
PEAK = 0.0        # largest bound seen in a product, as a check
KMAX = 48
NT = 1            # threads for element-wise work (numpy releases the GIL on large arrays)
POOL = None
RNGS = []
BIG = 1 << 20     # arrays above this many elements are split across threads


class FX:
    """an integer tensor i (held in float64) with value i * 2^-e; in float mode, e = 0"""
    __slots__ = ("i", "e")

    def __init__(s, i, e=0):
        s.i, s.e = i, e


def chk(b):
    global PEAK
    if b > PEAK:
        PEAK = b
    if b >= LIM:
        raise OverflowError(f"integer bound {b:.3g} reaches 2^53")


def amax(x):
    return float(max(x.max(), -x.min())) if x.size else 0.0


def pmap(f, x, *rest):
    """f over chunks along axis 0 of x (an array, or a tuple of arrays split alike), in threads
    when large; rest are passed whole. f(chunk, thread index, *rest)"""
    xs = x if isinstance(x, tuple) else (x,)
    if NT == 1 or xs[0].size < BIG or xs[0].shape[0] < NT:
        return f(x, 0, *rest)
    cut = np.linspace(0, xs[0].shape[0], NT + 1).astype(int)
    sl = [tuple(a[cut[j]:cut[j + 1]] for a in xs) for j in range(NT)]
    outs = list(POOL.map(lambda j: f(sl[j] if isinstance(x, tuple) else sl[j][0], j, *rest), range(NT)))
    return np.concatenate(outs, 0)


def _shr(x, j, s, stoch):
    y = x * 2.0 ** (-s)
    return np.floor(y + (RNGS[j].random(x.shape, dtype=np.float32) if stoch else 0.5))


def shr(xi, s, stoch=False):
    """xi / 2^s rounded to an integer; s <= 0 is an exact left shift"""
    if s <= 0:
        return xi * 2.0 ** (-s)
    return pmap(_shr, xi, s, stoch)


def flog2(m):
    return math.frexp(m)[1] - 1  # floor(log2 m) for m > 0


def requant(x, q, stoch=False):
    """move x to the grid on which its mean |value| lies in [2^(q-1), 2^q) units"""
    if not INT:
        return x
    m = float(pmap(lambda c, j: np.abs(c).sum(axis=tuple(range(1, c.ndim))).reshape(-1) if c.ndim > 1 else np.abs(c).sum(keepdims=True), x.i).sum()) / x.i.size if x.i.size else 0.0
    if m == 0:
        return x
    s = flog2(m) - (q - 1)
    return FX(shr(x.i, s, stoch), x.e - s)


def at(x, E, stoch=False):
    return shr(x.i, x.e - E, stoch)


def align(xs):
    """integers of every x on one common exponent, exact unless the bound forces a right shift"""
    E = max(x.e for x in xs)
    ms = [amax(x.i) * 2.0 ** (E - x.e) for x in xs]
    while max(ms) >= 2.0 ** 51:
        E -= 1
        ms = [m / 2 for m in ms]
    return [at(x, E) for x in xs], E


def add(a, b, sb=1):
    if not INT:
        return FX(a.i + sb * b.i)
    (ai, bi), E = align([a, b])
    return FX(ai + sb * bi, E)


def mm(a, b, ta=False, tb=False):
    A_ = np.swapaxes(a.i, -1, -2) if ta else a.i
    B_ = np.swapaxes(b.i, -1, -2) if tb else b.i
    if INT:
        chk(amax(A_) * amax(B_) * A_.shape[-1])
    return FX(np.matmul(A_, B_), a.e + b.e)


def mulc(x, real, ci, k):
    """multiply by a constant: real in float mode, ci * 2^-k in integer mode"""
    if not INT:
        return FX(x.i * DT(real))
    chk(amax(x.i) * ci)
    return FX(x.i * ci, x.e + k)


def isqrt(n):
    """floor(sqrt(n)) for integers 0 <= n < 2^52, exact"""
    r = np.floor(np.sqrt(n))
    r -= r * r > n
    r += (r + 1) * (r + 1) <= n
    return r


def rdiv(a, d):
    """round(a / d) for integers a and positive integers d, exact"""
    chk(amax(a) * 2 + amax(d))
    return np.floor_divide(2 * a + d, 2 * d)


# ---------------------------------------------------------------- nonlinear parts
LOGC = None


def rms_f(x, F):
    """RMSNorm without gain. Integer mode: y at exponent F and the cache (G, D) of 1/rms"""
    if not INT:
        r = 1.0 / np.sqrt((x.i * x.i).mean(-1, keepdims=True) + DT(1e-12))
        return FX(x.i * r), r
    xi = x.i
    chk(amax(xi) ** 2 * xi.shape[-1])
    s = np.maximum(np.sum(xi * xi, -1, keepdims=True), 1)
    lg = np.frexp(s)[1] - 1 - LOGC                    # floor(log2(s / C))
    G = np.floor((41 - lg) / 2)
    t = np.floor(s * 2.0 ** (2 * G - LOGC))           # s * 4^G / C, about 2^41
    D = isqrt(t)                                       # about sqrt(s / C) * 2^G
    num = xi * 2.0 ** (F + G)
    return FX(rdiv(num, D), F), (G, D)


def rms_b(dy, y, cache, ex):
    """backward of RMSNorm: dx = (dy - y mean(dy y)) / rms(x); y is the stored output"""
    if not INT:
        return FX((dy.i - y.i * (dy.i * y.i).mean(-1, keepdims=True)) * cache)
    G, D = cache
    chk(amax(dy.i) * amax(y.i) * dy.i.shape[-1])
    S = np.sum(dy.i * y.i, -1, keepdims=True)        # sum(dy y), exponent ed + Fy
    mS = requant(FX(S, dy.e + y.e + LOGC), 24)        # mean(dy y)
    chk(amax(y.i) * amax(mS.i))
    u = requant(add(dy, FX(y.i * mS.i, y.e + mS.e), -1), A.qd)
    P = 12
    return FX(rdiv(u.i * 2.0 ** (G + P), D), u.e - ex + P)


TAB = np.floor(2.0 ** (30 - np.arange(65536) / 65536) + 0.5)  # 2^(30 - r/2^16), r < 2^16
L2E = 94548                                                    # round(log2(e) * 2^16)


def _smx(z, j, Se, mask, F):
    m = (np.where(mask, z, -LIM) if mask is not None else z).max(-1, keepdims=True)
    z = np.minimum(z - m, 0)                                  # <= 0; masked entries are zeroed below
    z20 = np.floor(np.ldexp(z, 20 - Se) + 0.5)                # units of 2^-20
    chk(amax(z20) * L2E)
    a = -np.floor(z20 * (L2E * 2.0 ** -20) + 0.5)             # -z log2(e) in units of 2^-16, >= 0
    ai = a.astype(np.int64)
    n = np.minimum(ai >> 16, 80).astype(np.int32)
    num = np.floor(np.ldexp(np.take(TAB, ai & 0xFFFF), -n) + 0.5)
    if mask is not None:
        num *= mask
    return rdiv(np.ldexp(num, F), num.sum(-1, keepdims=True))


def softmax_f(S, mask, F):
    """softmax over the last axis; integer mode returns integers at exponent F (rows sum to ~2^F)"""
    if not INT:
        z = S.i if mask is None else np.where(mask, S.i, -np.inf)
        z = np.exp(z - z.max(-1, keepdims=True))
        return FX(z / z.sum(-1, keepdims=True))
    return FX(pmap(_smx, S.i, S.e, mask, F), F)


def softmax_b(dP, P):
    """dS = P (dP - sum(dP P))"""
    if not INT:
        return FX(P.i * (dP.i - (dP.i * P.i).sum(-1, keepdims=True)))
    chk(amax(dP.i) * 2.0 ** P.e * dP.i.shape[-1])
    chk(2.0 ** P.e * 2 * amax(dP.i) * 2.0 ** P.e)
    def f(c, j):
        d, p = c
        dot = np.sum(d * p, -1, keepdims=True)
        return p * (d * 2.0 ** P.e - dot)
    return FX(pmap(f, (dP.i, P.i)), dP.e + 2 * P.e)


# ---------------------------------------------------------------- storage rules
def width(xi, signed):
    if xi.size == 0:
        return 2
    hi = float(xi.max())
    if not signed:
        return max(1, int(hi).bit_length())
    lo = float(xi.min())
    return max(2, int(hi).bit_length() + 1, int(-lo - 1).bit_length() + 1 if lo < 0 else 0)


def clipk(xi, k, signed):
    return np.clip(xi, -(2.0 ** (k - 1)), 2.0 ** (k - 1) - 1) if signed else np.clip(xi, 0, 2.0 ** k - 1)


class Stored:
    """one stored tensor: its grid, width over time and clip count"""

    def __init__(s, q, kfix, signed, tau):
        s.q, s.kfix, s.signed, s.tau = q, kfix, signed, tau
        s.k, s.e, s.ksum, s.nsum, s.clips, s.steps = 2, 0, 0.0, 0.0, 0, 0

    def store(s, x, wt=None, ref=None):
        if not INT:
            return x
        y = requant(x, s.q, STOCH)
        xi = y.i
        if A.rule == "dbw":
            s.k = min(width(xi, s.signed), KMAX)
        elif A.rule == "clip":
            s.k = s.kfix
        else:
            w = np.abs(xi) if wt is None else np.abs(wt.i)
            r = xi if ref is None else ref.i * 2.0 ** (y.e - ref.e)
            tot = float((np.abs(r) * w).sum())
            k = max(2, s.k - 1)
            while k < KMAX and float((np.abs(xi - clipk(xi, k, s.signed)) * w).sum()) > s.tau * tot:
                k += 1
            s.k = k
        c = clipk(xi, s.k, s.signed)
        s.clips += int((c != xi).sum())
        if STOCH:  # count training steps only
            s.ksum += s.k * xi.size
            s.nsum += xi.size
        return FX(c, y.e)


# ---------------------------------------------------------------- model
class Model:
    def __init__(s, a, rng):
        C, s.L, s.H = a.width, a.layers, a.heads
        s.C, s.dh, s.T = C, C // a.heads, a.ctx
        sd = 0.02 / math.sqrt(2 * a.layers)
        shapes = [("tok", (256, C), 0.02), ("pos", (a.ctx, C), 0.02)]
        for l in range(a.layers):
            shapes += [(f"qkv{l}", (C, 3 * C), 0.02), (f"proj{l}", (C, C), sd),
                       (f"fc{l}", (C, 4 * C), 0.02), (f"out{l}", (4 * C, C), sd)]
        s.names = [n for n, _, _ in shapes]
        s.W = {n: FX(rng.normal(0, sd_, sh).astype(DT)) for n, sh, sd_ in shapes}
        s.N = sum(w.i.size for w in s.W.values())
        q = [int(v) for v in a.q.split(",")]
        k = [int(v) for v in a.k.split(",")]
        s.st = {n: {"w": Stored(q[0], k[0], True, a.tau), "g": Stored(q[1], k[1], True, a.tau),
                    "m": Stored(q[2], k[2], True, a.tau), "v": Stored(q[3], k[3], False, a.tau)} for n in s.names}
        s.M = {n: FX(np.zeros_like(w.i), 0) for n, w in s.W.items()}
        s.V = {n: FX(np.zeros_like(w.i), 0) for n, w in s.W.items()}
        if INT:
            for n in s.names:
                s.W[n] = s.st[n]["w"].store(FX(np.floor(s.W[n].i * 2.0 ** 40 + 0.5), 40))
                s.st[n]["w"].ksum = s.st[n]["w"].nsum = 0
        sites = ["a1", "q", "k", "v", "y", "a2", "z"]
        s.act = {(l, n): Stored(a.qa, a.ka, n != "z", a.taua) for l in range(a.layers) for n in sites}
        s.act[("f", "af")] = Stored(a.qa, a.ka, True, a.taua)
        s.pbits = [0.0, 0.0]  # attention probabilities: bits and elements stored
        s.mask = np.tril(np.ones((a.ctx, a.ctx), bool))

    def keep(s, site, x):
        return s.act[site].store(x)

    def forward(s, x, y):
        B, T = x.shape
        C, H, dh = s.C, s.H, s.dh
        N = B * T
        W = s.W
        oh = np.zeros((N, 256), DT)
        oh[np.arange(N), x.reshape(-1)] = 1
        tok = FX(W["tok"].i[x.reshape(-1)], W["tok"].e)
        pos = FX(np.tile(W["pos"].i[:T], (B, 1)), W["pos"].e)
        h = requant(add(tok, pos), A.qr)
        cache = []
        mask = s.mask[:T, :T]
        for l in range(s.L):
            c = {}
            c["ex1"] = h.e
            a1, c["r1"] = rms_f(h, A.qa)
            a1 = c["a1"] = s.keep((l, "a1"), a1)
            qkv = mm(a1, W[f"qkv{l}"]).i.reshape(B, T, 3, H, dh)
            e = a1.e + W[f"qkv{l}"].e
            q, k, v = (FX(np.ascontiguousarray(qkv[:, :, j].transpose(0, 2, 1, 3)), e) for j in range(3))
            q, k, v = c["q"], c["k"], c["v"] = s.keep((l, "q"), q), s.keep((l, "k"), k), s.keep((l, "v"), v)
            S = mulc(mm(q, k, tb=True), 1 / math.sqrt(dh), round(2 ** 10 / math.sqrt(dh)), 10)
            P = c["P"] = softmax_f(S, mask, 15)
            if INT and STOCH:
                s.pbits[0] += width(P.i, False) * P.i.size
                s.pbits[1] += P.i.size
            yt = mm(P, v)
            yt = c["y"] = s.keep((l, "y"), FX(yt.i.transpose(0, 2, 1, 3).reshape(N, C), yt.e))
            h = requant(add(h, mm(yt, W[f"proj{l}"])), A.qr)
            c["ex2"] = h.e
            a2, c["r2"] = rms_f(h, A.qa)
            a2 = c["a2"] = s.keep((l, "a2"), a2)
            f = mm(a2, W[f"fc{l}"])
            z = c["z"] = s.keep((l, "z"), FX(np.maximum(f.i, 0), f.e))
            h = requant(add(h, mm(z, W[f"out{l}"])), A.qr)
            cache.append(c)
        exf = h.e
        af, rf = rms_f(h, A.qa)
        af = s.keep(("f", "af"), af)
        lg = mm(af, W["tok"], tb=True)
        lf = lg.i.astype(np.float64) * 2.0 ** -lg.e     # reported loss only
        mx = lf.max(1, keepdims=True)
        lse = mx[:, 0] + np.log(np.exp(lf - mx).sum(1))
        loss = float(np.mean(lse - lf[np.arange(N), y.reshape(-1)]))
        s.fwd = (x, y, oh, cache, exf, af, rf, lg, B, T)
        return loss

    def backward(s):
        x, y, oh, cache, exf, af, rf, lg, B, T = s.fwd
        C, H, hd, W = s.C, s.H, s.dh, s.W
        N = B * T
        assert N & (N - 1) == 0, "batch * ctx must be a power of two"
        lgN = N.bit_length() - 1
        G = {}
        Pd = softmax_f(lg, None, 20)
        Pd.i[np.arange(N), y.reshape(-1)] -= 1.0 if not INT else 2.0 ** 20
        dl = FX(Pd.i / N, 0) if not INT else FX(Pd.i, 20 + lgN)
        dl = requant(dl, A.qd)
        G["tok"] = mm(dl, af, ta=True)
        daf = requant(mm(dl, W["tok"]), A.qd)
        dh = requant(rms_b(daf, af, rf, exf), A.qr)
        for l in reversed(range(s.L)):
            c = cache[l]
            d = requant(dh, A.qd)
            G[f"out{l}"] = mm(c["z"], d, ta=True)
            dz = mm(d, W[f"out{l}"], tb=True)
            dz = requant(FX(dz.i * (c["z"].i > 0), dz.e), A.qd)
            G[f"fc{l}"] = mm(c["a2"], dz, ta=True)
            da2 = requant(mm(dz, W[f"fc{l}"], tb=True), A.qd)
            dh = requant(add(dh, rms_b(da2, c["a2"], c["r2"], c["ex2"])), A.qr)
            d = requant(dh, A.qd)
            G[f"proj{l}"] = mm(c["y"], d, ta=True)
            dy = requant(mm(d, W[f"proj{l}"], tb=True), A.qd)
            dy = FX(np.ascontiguousarray(dy.i.reshape(B, T, H, hd).transpose(0, 2, 1, 3)), dy.e)
            dP = requant(mm(dy, c["v"], tb=True), A.qd)
            dv = mm(c["P"], dy, ta=True)
            dS = requant(softmax_b(dP, c["P"]), A.qd)
            dS = mulc(dS, 1 / math.sqrt(hd), round(2 ** 10 / math.sqrt(hd)), 10)
            dq = requant(mm(dS, c["k"]), A.qd)
            dk = requant(mm(dS, c["q"], ta=True), A.qd)
            dv = requant(dv, A.qd)
            parts = [dq, dk, dv]
            if INT:
                ints, E = align(parts)
            else:
                ints, E = [p.i for p in parts], 0
            dqkv = FX(np.stack([t.transpose(0, 2, 1, 3) for t in ints], 2).reshape(N, 3 * C), E)
            G[f"qkv{l}"] = mm(c["a1"], dqkv, ta=True)
            da1 = requant(mm(dqkv, W[f"qkv{l}"], tb=True), A.qd)
            dh = requant(add(dh, rms_b(da1, c["a1"], c["r1"], c["ex1"])), A.qr)
        d = requant(dh, A.qd)
        G["tok"] = add(G["tok"], mm(FX(oh, 0), d, ta=True))
        G["pos"] = FX(d.i.reshape(B, T, C).sum(0), d.e)
        if T < s.T:
            G["pos"] = FX(np.concatenate([G["pos"].i, np.zeros((s.T - T, C), DT)]), G["pos"].e)
        s.fwd = None
        return G


# ---------------------------------------------------------------- Adam
B1N, B1C, B2N, B2C = 58982, 6554, 62259, 3277  # 0.9, 0.1, 0.95, 0.05 in units of 2^-16


def step(model, G, t, lr):
    a = A
    names = model.names
    c1, c2 = 1 - 0.9 ** (t + 1), 1 - 0.95 ** (t + 1)
    if not INT:
        nrm = math.sqrt(sum(float((G[n].i.astype(np.float64) ** 2).sum()) for n in names))
        f = min(1.0, 1.0 / (nrm + 1e-6))
        for n in names:
            g = G[n].i * DT(f)
            M, V, w = model.M[n], model.V[n], model.W[n]
            M.i = DT(0.9) * M.i + DT(0.1) * g
            V.i = DT(0.95) * V.i + DT(0.05) * g * g
            upd = DT(lr) * (M.i / DT(c1)) / (np.sqrt(V.i / DT(c2)) + DT(1e-8)) + DT(lr * a.wd) * w.i
            w.i = w.i - upd
        return nrm
    # gradients are stored first, then clipped to norm 1 by an exact integer factor
    gs = {n: model.st[n]["g"].store(G[n]) for n in names}
    E = max(2 * g.e for g in gs.values())
    tot = 0
    for g in gs.values():
        chk(amax(g.i) ** 2 * g.i.size)
        tot += int(np.sum(g.i * g.i)) << (E - 2 * g.e)
    nrm = math.sqrt(tot) * 2.0 ** (-E / 2)
    if tot > (1 << E):
        f = math.isqrt((1 << (32 + E)) // tot)            # about 2^16 / norm
        gs = {n: FX(shr(g.i * f, 16), g.e) for n, g in gs.items()}
    Q1 = round(2 ** 16 / c1)
    Q2 = round(2 ** 16 / c2)
    LR = round(lr * 2 ** 24)
    LW = round(lr * a.wd * 2 ** 24)
    for n in names:
        st, g, w = model.st[n], gs[n], model.W[n]
        M, V = model.M[n], model.V[n]
        M = model.M[n] = st["m"].store(add(FX(M.i * B1N, M.e + 16), FX(g.i * B1C, g.e + 16)))
        chk(amax(g.i) ** 2 * B2C)
        V = model.V[n] = st["v"].store(add(FX(V.i * B2N, V.e + 16), FX(g.i * g.i * B2C, 2 * g.e + 16)))
        vi, ev = np.maximum(V.i, 1), V.e             # a stored v below one unit counts as one unit
        if ev % 2:
            vi, ev = vi * 2, ev + 1
        chk(amax(vi) * Q2)
        D = isqrt(vi * Q2)                             # sqrt(v / c2) * 2^((ev + 16) / 2)
        u = M.i * Q1                                   # m / c1 * 2^(M.e + 16)
        mu = amax(u)
        k1 = max(0, 50 - int(mu).bit_length()) if mu > 0 else 0
        r = requant(FX(rdiv(u * 2.0 ** k1, D), k1 - (ev + 16) // 2 + M.e + 16), 20)
        chk(amax(r.i) * LR)
        upd = FX(r.i * LR, r.e + 24)
        chk(amax(w.i) * LW)
        upd = add(upd, FX(w.i * LW, w.e + 24))
        model.W[n] = st["w"].store(add(w, upd, -1), wt=M, ref=upd)
    return nrm


# ---------------------------------------------------------------- training
def setup(a):
    global A, INT, DT, RNG, LOGC
    A = a
    INT = a.mode == "int"
    DT = np.float64 if INT or a.dtype == "float64" else np.float32
    global NT, POOL, RNGS
    RNG = np.random.default_rng(a.seed + 1000)
    NT = max(1, a.threads)
    RNGS = [np.random.default_rng([a.seed, 1000, j]) for j in range(NT)]
    if NT > 1 and POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        POOL = ThreadPoolExecutor(NT)
    assert a.width & (a.width - 1) == 0, "width must be a power of two"
    LOGC = a.width.bit_length() - 1


def batch(src, n, r, T):
    i = r.integers(0, len(src) - T - 1, n)
    xy = np.stack([np.asarray(src[j:j + T + 1]) for j in i]).astype(np.int64)
    return xy[:, :-1], xy[:, 1:]


def main(a):
    global STOCH
    setup(a)
    train = np.memmap(a.data, dtype=np.uint8, mode="r")
    val = np.memmap(a.val, dtype=np.uint8, mode="r")
    rng = np.random.default_rng(a.seed)
    model = Model(a, np.random.default_rng(a.seed))
    steps = int(a.tokens // (a.batch * a.ctx))

    def lr_at(t):
        if t < a.warmup:
            return a.lr * (t + 1) / a.warmup
        r = (t - a.warmup) / max(1, steps - a.warmup)
        return a.lr * (0.1 + 0.45 * (1 + math.cos(math.pi * r)))

    def evaluate():
        global STOCH
        STOCH = False
        r = np.random.default_rng(12345)
        ls = [model.forward(*batch(val, a.batch, r, a.ctx)) for _ in range(a.eval_batches)]
        model.fwd = None
        STOCH = True
        return float(np.mean(ls))

    def bits():
        if not INT:
            return {k: 32.0 for k in "wgmv"}, 32.0
        st = {k: sum(model.st[n][k].ksum for n in model.names) / max(1, sum(model.st[n][k].nsum for n in model.names)) for k in "wgmv"}
        ab = sum(s.ksum for s in model.act.values()) + model.pbits[0]
        an = sum(s.nsum for s in model.act.values()) + model.pbits[1]
        return st, ab / max(1, an)

    log, t0 = [], time.time()
    for t in range(steps):
        x, y = batch(train, a.batch, rng, a.ctx)
        loss = model.forward(x, y)
        G = model.backward()
        lr = lr_at(t)
        nrm = step(model, G, t, lr)
        if t % 50 == 0 or t == steps - 1:
            sb, abits = bits()
            rec = {"step": t, "loss": loss, "gnorm": nrm, "lr": lr, "sec": time.time() - t0,
                   **{"bits_" + k: v for k, v in sb.items()}, "bits_act": abits}
            if t % a.eval_every == 0 or t == steps - 1:
                rec["val"] = evaluate()
            log.append(rec)
            print(json.dumps(rec), flush=True)
    sb, abits = bits()
    nact = sum(s.nsum for s in model.act.values()) + model.pbits[1]
    res = {"name": a.name, "mode": a.mode, "rule": a.rule if INT else "float", "q": a.q, "qa": a.qa, "qd": a.qd,
           "qr": a.qr, "k": a.k, "ka": a.ka, "tau": a.tau, "taua": a.taua, "seed": a.seed, "params": model.N,
           "steps": steps, "tokens": steps * a.batch * a.ctx, "lr": a.lr, "val_file": os.path.basename(a.val),
           "val": log[-1]["val"], "val_bits_per_byte": log[-1]["val"] / math.log(2),
           "avg_bits": sb, "avg_bits_total": sum(sb.values()), "act_bits": abits,
           "act_elems_per_step": nact / max(1, steps), "p_bits": model.pbits[0] / max(1, model.pbits[1]),
           "clips": {k: sum(model.st[n][k].clips for n in model.names) for k in "wgmv"},
           "act_clips": sum(s.clips for s in model.act.values()), "peak_bound_log2": math.log2(PEAK) if PEAK else 0,
           "sec": time.time() - t0, "log": log}
    with open(a.out, "a") as f:
        f.write(json.dumps(res) + "\n")
    print("RESULT", a.name, "val", round(res["val"], 4), "bits", round(res["avg_bits_total"], 2), "act", round(abits, 2))
    return res


if __name__ == "__main__":
    main(parse())
