"""Tests for itx.py. Run: python test_itx.py  (prints one line per test, exits non-zero on failure)"""
import math
import sys

import numpy as np

import itx

fails = []


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name + ": " + detail, flush=True)
    if not ok:
        fails.append(name)


def args(mode, **kw):
    a = itx.parse(["--mode", mode, "--layers", "2", "--width", "16", "--heads", "2", "--ctx", "8",
                   "--batch", "4", "--dtype", "float64"])
    for k, v in kw.items():
        setattr(a, k, v)
    itx.setup(a)
    return a


r = np.random.default_rng(0)
args("int")

# 1. products equal plain int64 arithmetic
a = r.integers(-2 ** 14, 2 ** 14, (64, 512)).astype(np.float64)
b = r.integers(-2 ** 14, 2 ** 14, (512, 48)).astype(np.float64)
p = itx.mm(itx.FX(a), itx.FX(b)).i
q = a.astype(np.int64) @ b.astype(np.int64)
report("product equals int64", np.array_equal(p.astype(np.int64), q), f"{p.size} entries, bound 2^{math.log2(itx.PEAK):.1f}")
try:
    itx.mm(itx.FX(np.full((2, 4), 2.0 ** 26)), itx.FX(np.full((4, 2), 2.0 ** 26)))
    report("bound check stops overflow", False, "no error")
except OverflowError:
    report("bound check stops overflow", True, "2^26 x 2^26 x 4 refused")
itx.PEAK = 0.0

# 2. integer square root and rounded division
n = np.concatenate([r.integers(0, 2 ** 52, 200000), np.arange(0, 5000), (np.arange(1, 3000) ** 2), (np.arange(1, 3000) ** 2 - 1)]).astype(np.float64)
s = itx.isqrt(n)
ref = np.array([math.isqrt(int(v)) for v in n], dtype=np.float64)
report("isqrt equals math.isqrt", np.array_equal(s, ref), f"{n.size} values up to 2^52")
x = r.integers(-2 ** 40, 2 ** 40, 100000).astype(np.float64)
d = r.integers(1, 2 ** 20, 100000).astype(np.float64)
got = itx.rdiv(x, d)
want = np.array([(2 * int(u) + int(v)) // (2 * int(v)) for u, v in zip(x, d)], dtype=np.float64)
report("rdiv equals exact rounding", np.array_equal(got, want), f"{x.size} pairs")

# 3. integer softmax against float64
S = r.normal(0, 3, (64, 4, 8, 8))
mask = np.tril(np.ones((8, 8), bool))
Sx = itx.FX(np.floor(S * 2 ** 12 + 0.5), 12)
P = itx.softmax_f(Sx, mask, 15)
z = np.where(mask, Sx.i * 2.0 ** -12, -np.inf)
Pf = np.exp(z - z.max(-1, keepdims=True))
Pf /= Pf.sum(-1, keepdims=True)
err = np.abs(P.i * 2.0 ** -15 - Pf).max()
report("integer softmax vs float64", err < 2e-4, f"max abs error {err:.2e} (grid 2^-15 = {2 ** -15:.1e})")
S2 = r.normal(0, 4, (512, 256))
P2 = itx.softmax_f(itx.FX(np.floor(S2 * 2 ** 10 + 0.5), 10), None, 20)
Pf2 = np.exp(S2 - S2.max(1, keepdims=True))
Pf2 /= Pf2.sum(1, keepdims=True)
z2 = np.floor(S2 * 2 ** 10 + 0.5) * 2.0 ** -10
Pf2 = np.exp(z2 - z2.max(1, keepdims=True)); Pf2 /= Pf2.sum(1, keepdims=True)
err2 = np.abs(P2.i * 2.0 ** -20 - Pf2).max() / Pf2.max()
report("integer output softmax vs float64", err2 < 2e-4, f"max error {err2:.2e} of the largest probability")

# 4. integer RMSNorm against float64
X = r.normal(0, 1, (256, 16)) * r.uniform(0.01, 100, (256, 1))
Xx = itx.FX(np.floor(X * 2 ** 10 + 0.5), 10)
Y, cache = itx.rms_f(Xx, 12)
Xq = Xx.i * 2.0 ** -10
Yf = Xq / np.sqrt((Xq ** 2).mean(1, keepdims=True))
err = np.abs(Y.i * 2.0 ** -12 - Yf).max()
report("integer RMSNorm vs float64", err < 2 ** -11, f"max abs error {err:.2e} (grid 2^-12)")
dY = r.normal(0, 1, (256, 16))
dYx = itx.FX(np.floor(dY * 2 ** 12 + 0.5), 12)
dX = itx.rms_b(dYx, Y, cache, Xx.e)
Yq = Y.i * 2.0 ** -12
dYq = dYx.i * 2.0 ** -12
rmsx = np.sqrt((Xq ** 2).mean(1, keepdims=True))
dXf = (dYq - Yq * (dYq * Yq).mean(1, keepdims=True)) / rmsx
rel = np.abs(dX.i * 2.0 ** -dX.e - dXf).max() / np.abs(dXf).max()
report("integer RMSNorm backward vs float64", rel < 1e-2, f"max error {rel:.2e} of the largest value (errors kept at qd = 8 bits)")

# 5. float64 gradients against finite differences
a = args("float")
m = itx.Model(a, np.random.default_rng(3))
xb = r.integers(0, 256, (4, 9))
x, y = xb[:, :-1], xb[:, 1:]
m.forward(x, y)
G = m.backward()
worst = 0.0
for nme in ["tok", "pos", "qkv0", "proj1", "fc0", "out1"]:
    for _ in range(4):
        idx = tuple(r.integers(0, s) for s in m.W[nme].i.shape)
        h = 1e-5
        old = m.W[nme].i[idx]
        m.W[nme].i[idx] = old + h
        lp = m.forward(x, y)
        m.W[nme].i[idx] = old - h
        lm = m.forward(x, y)
        m.W[nme].i[idx] = old
        num = (lp - lm) / (2 * h)
        an = G[nme].i[idx]
        worst = max(worst, abs(num - an) / max(1e-4, abs(num) + abs(an)))
m.fwd = None
report("float64 gradient vs finite differences", worst < 1e-4, f"worst relative error {worst:.1e} over 24 weights")

# 6. integer gradients against float64 gradients on the same weights
Wf = {k: v.i.copy() for k, v in m.W.items()}
Gf = G
for qa, qd in ((16, 16), (8, 8)):
    a = args("int", qa=qa, qd=qd, qr=20)
    mi = itx.Model(a, np.random.default_rng(3))
    for k in mi.names:
        mi.W[k] = itx.FX(np.floor(Wf[k] * 2 ** 24 + 0.5), 24)
    itx.STOCH = False
    li = mi.forward(x, y)
    Gi = mi.backward()
    cos = []
    for k in mi.names:
        gi = Gi[k].i * 2.0 ** -Gi[k].e
        gf = Gf[k].i
        cos.append(float((gi * gf).sum() / (np.linalg.norm(gi) * np.linalg.norm(gf) + 1e-30)))
    itx.STOCH = True
    worstc = min(cos)
    report(f"integer gradient vs float64 (qa={qa}, qd={qd})", worstc > (0.9999 if qa == 16 else 0.98),
           f"lowest cosine over {len(cos)} tensors {worstc:.5f}, bound 2^{math.log2(itx.PEAK):.1f}")

# 7. one integer Adam step against float64 Adam on the same gradient
a = args("float")
mf = itx.Model(a, np.random.default_rng(3))
mf.forward(x, y)
Gf = mf.backward()
W0 = {k: v.i.copy() for k, v in mf.W.items()}
itx.step(mf, Gf, 5, 8e-3)
a = args("int", q="20,16,16,20")
mi = itx.Model(a, np.random.default_rng(3))
for k in mi.names:
    mi.W[k] = itx.FX(np.floor(W0[k] * 2 ** 24 + 0.5), 24)
Gq = {k: itx.FX(np.floor(Gf[k].i * 2 ** 30 + 0.5), 30) for k in mi.names}
itx.step(mi, Gq, 5, 8e-3)
cos, cosr, fl = [], [], []
for k in mi.names:
    di = mi.W[k].i * 2.0 ** -mi.W[k].e - W0[k]
    df = mf.W[k].i - W0[k]
    ok = mi.V[k].i >= 256  # v resolved to at least 8 bits; below one unit v is floored (a larger epsilon)
    c = lambda u, v: float((u * v).sum() / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-30))
    cos.append(c(di, df)); cosr.append(c(di[ok], df[ok])); fl.append(1 - ok.mean())
report("integer Adam step vs float64 where v is resolved", min(cosr) > 0.99999,
       f"lowest cosine {min(cosr):.6f}; over all elements {min(cos):.4f}, where up to {max(fl):.0%} of a tensor's v sits below 2^8 units")

# 8. threaded element-wise work gives the same integers as one thread
a = args("int")
Sb = itx.FX(np.floor(r.normal(0, 3, (8, 4, 256, 256)) * 2 ** 12 + 0.5), 12)
mk = np.tril(np.ones((256, 256), bool))
P1 = itx.softmax_f(Sb, mk, 15).i
dPb = itx.FX(np.floor(r.normal(0, 1, P1.shape) * 2 ** 8), 8)
B1 = itx.softmax_b(dPb, itx.FX(P1, 15)).i
R1 = itx.requant(itx.FX(Sb.i * 3, 12), 8).i
a = args("int", threads=4)
itx.setup(a)
P4 = itx.softmax_f(Sb, mk, 15).i
B4 = itx.softmax_b(dPb, itx.FX(P4, 15)).i
R4 = itx.requant(itx.FX(Sb.i * 3, 12), 8).i
report("threads give identical integers", np.array_equal(P1, P4) and np.array_equal(B1, B4) and np.array_equal(R1, R4),
       f"softmax, its backward and a rescale on {P1.size} entries, 1 vs 4 threads")

print("FAILED: " + ", ".join(fails) if fails else "ALL PASSED")
sys.exit(1 if fails else 0)
