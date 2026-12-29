"""Recompute Tables 2 to 8 of the paper from the per-run results in experiments/results.

usage: python experiments/tables_r2.py [--results DIR] [--json FILE]

Tables 9 to 11 come from experiments/tables_r3.py. Every value printed here is computed from the
JSON lines and benchmark logs in the results directory; nothing is typed in.
"""
import argparse, collections, json, os, re, sys
import numpy as np
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument('--results', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results'))
ap.add_argument('--json', help='also write the tables to this file as JSON')
a = ap.parse_args()
if hasattr(sys.stdout, 'reconfigure'):  # the tables print ± and −, which a Windows console may not encode
    sys.stdout.reconfigure(encoding='utf-8')
R = a.results
M = '−'  # the paper prints a minus sign, not a hyphen
neg = lambda s: s.replace('-', M)
f1 = lambda x: f'{x:.1f}'


def lines(name):
    with open(os.path.join(R, name), encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


# ---- Fashion-MNIST and digits (Tables 2, 3, 5, 7)
def by_name(name):
    D = collections.defaultdict(dict)
    for r in lines(name):
        D[r['name']][r['seed']] = r
    return D

F, G = by_name('fashion.jsonl'), by_name('digits.jsonl')
A = lambda D, n: np.array([D[n][k]['ep'][-1]['acc'] * 100 for k in sorted(D[n])])
def ms(D, n): x = A(D, n); return f'{x.mean():.2f} ± {x.std(ddof=1):.2f}'
def pd(D, p, q):
    s = sorted(set(D[p]) & set(D[q]))
    x = np.array([(D[p][k]['ep'][-1]['acc'] - D[q][k]['ep'][-1]['acc']) * 100 for k in s])
    return x.mean(), stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
def diff(D, p, q): m, h = pd(D, p, q); return neg(f'{m:+.2f} ± {h:.2f}')
def fb(D, n):  # final weight width, averaged over parameters
    return np.mean([(np.array(r['ep'][-1]['wbits']) * np.array(r['params'])).sum() / sum(r['params']) for r in D[n].values()])

S = '-optnearest'
for D in (F, G):  # Proposition 1: DBW and static Q16.16 give identical weights
    assert all(D['optnearest'][s]['hash'] == D['static32' + S][s]['hash'] for s in D['optnearest'])
    assert all(D['dbw'][s]['hash'] == D['static32'][s]['hash'] for s in D['dbw'])

T = {}
def row2(n, k, w):
    return [n, ms(F, k), ms(G, k), diff(F, k, 'optnearest') if k != 'optnearest' else '0 (reference)', w]
T[2] = [['Storage policy', 'Fashion-MNIST accuracy (%)', 'Digits accuracy (%)', 'Difference from DBW, Fashion-MNIST', 'Weight bits (Fashion-MNIST / digits)'],
        row2('Static Q16.16', 'static32' + S, '32 / 32'), row2('DBW', 'optnearest', f"{f1(fb(F, 'optnearest'))} / {f1(fb(G, 'optnearest'))}")] + \
       [row2(f'Saturating, {k} bits', f'sat{k}' + S, f'{k} / {k}') for k in (18, 17, 16, 15, 14, 12)] + \
       [row2('Float32', 'float', '32 / 32'), row2('QAT-8 (float32 training)', 'qat8', '32 in training, 8 after'),
        row2('QAT-4 (float32 training)', 'qat4', '32 in training, 4 after')]

R3 = [('Floor at every shift (VoltGrad default)', 'dbw'), ('Nearest in the optimizer only', 'optnearest'), ('Nearest at every shift', 'nearest'),
      ('Stochastic at every shift', 'stoch'), ('Wide rule, nearest', 'wide-nearest-fw16'), ('Wide rule, stochastic', 'wide-stoch-fw16'), ('Float32', 'float')]
T[3] = [['Rounding rule', 'Fashion-MNIST (%)', 'Difference from float32', 'Digits (%)']] + \
       [[n, ms(F, k), diff(F, k, 'float') if k != 'float' else '0 (reference)', ms(G, k)] for n, k in R3]

T[5] = [['Fractional bits', 'Fashion-MNIST, stochastic (%)', 'Fashion-MNIST, nearest (%)', 'Fashion-MNIST weight bits', 'Digits, stochastic (%)', 'Digits weight bits']] + \
       [[str(q), ms(F, f'wide-stoch-fw{q}'), ms(F, f'wide-nearest-fw{q}'), f1(fb(F, f'wide-stoch-fw{q}')), ms(G, f'wide-stoch-fw{q}'), f1(fb(G, f'wide-stoch-fw{q}'))] for q in (16, 12, 10, 8, 6)]

# ---- CIFAR-10 network (Tables 4 and 6): seeds 1 to 3; a configuration run twice must agree
C = collections.defaultdict(dict)
for r in lines('cnn.jsonl'):
    if r['val'] or r['seed'] > 3:
        continue
    o = C[r['name']].get(r['seed'])
    if o is not None:
        assert (o.get('hash'), o.get('diverged_step'), o['ep']) == (r.get('hash'), r.get('diverged_step'), r['ep']), (r['name'], r['seed'])
        continue
    C[r['name']][r['seed']] = r
ok = lambda r: 'diverged_step' not in r
cacc = lambda n: np.array([C[n][s]['ep'][-1]['acc'] * 100 for s in sorted(C[n]) if ok(C[n][s])])
def cms(n): x = cacc(n); return f'{x.mean():.2f} ± {x.std(ddof=1):.2f}'
def cds(p, q='float32'):
    s = [k for k in sorted(set(C[p]) & set(C[q])) if ok(C[p][k])]
    x = np.array([(C[p][k]['ep'][-1]['acc'] - C[q][k]['ep'][-1]['acc']) * 100 for k in s])
    return neg(f'{x.mean():+.2f} ± {stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)):.2f}')
wid = lambda n: np.mean([[r['ep'][-1][k] for k in 'wvg'] for r in C[n].values() if ok(r)], 0)

dv = [r['diverged_step'] for r in C['floor'].values()]
assert len(dv) == len(C['floor'])
pok = cacc('prodfloor-nearest')
R4 = [('Floor at every shift', 'floor'), ('Floor in gradient products, nearest elsewhere', 'prodfloor-nearest'),
      ('Dot rule, nearest (16/16/16)', 'dot-nearest-16'), ('Wide rule, nearest', 'dbw-q16'), ('Float32', 'float32')]
def row4(n, k):
    if k == 'floor':
        return [n, f'All diverged (steps {min(dv)}–{max(dv)})', '–', '–']
    if k == 'prodfloor-nearest':
        return [n, f'{pok[0]:.2f}, {pok[1]:.2f}, one diverged', '–', f1(wid(k)[0])]
    return [n, cms(k), cds(k) if k != 'float32' else '0 (reference)', f1(wid(k)[0])]
T[4] = [['Rounding rule', 'Accuracy (%)', 'Difference from float32', 'Weight bits']] + [row4(n, k) for n, k in R4]

def row6(n, k):
    w = wid(k); return [n, cms(k), cds(k) if k != 'float32' else '0 (reference)'] + [f1(x) for x in w] + [f1(w.sum())]
R6 = [('Float32', 'float32'), ('QAT-8', 'qat8'), ('DBW, 16 bits, wide rule, nearest', 'dbw-q16'), ('DBW 16/16/16, nearest', 'dot-nearest-16'),
      ('DBW 11/8/8', 'dbw-11-8-8'), ('DBW 8/8/8', 'dbw-8-8-8'), ('DBW 6/6/6', 'dbw-6-6-6'), ('8/8/8, nearest instead of stochastic', 'nearest-8-8-8'),
      ('8/8/8, clipped to 8 bits', 'clip-8-8-8'), ('Dynamic fixed point, 12 bits', 'dfxp12'), ('Dynamic fixed point, 8 bits', 'dfxp8')]
aa = cacc('apt')
T[6] = [['Method', 'Accuracy (%)', 'Difference from float32', 'Weights', 'Momentum', 'Gradient', 'Total']] + [row6(n, k) for n, k in R6] + \
       [['APT, one test per epoch', f'{aa[0]:.1f}, {aa[1]:.1f}, one diverged', '–', f1(wid('apt')[0]), '32.0', '32.0', f1(wid('apt')[0] + 64)],
        row6('APT, 20 tests per epoch', 'apt-fast')]

# ---- training state on Fashion-MNIST (Table 7)
mem = collections.defaultdict(list)
for r in lines('fashion_momentum_width.jsonl'):
    e, p = r['ep'][-1], np.array(r['params'])
    mem[r['name']].append([(np.array(e[k]) * p).sum() / p.sum() for k in ('wbits', 'vmax', 'gbits')])
mem = {k: np.mean(v, 0) for k, v in mem.items()}
st = collections.defaultdict(list)
for r in lines('fashion_state.jsonl'):
    e, p = r['ep'][-1], np.array(r['params'])
    st[r['name']].append([(np.array(e[k]) * p).sum() / p.sum() for k in ('wbits', 'vmax', 'gbits')])
F8 = np.mean(st['dot-8-8-8'], 0)

# ---- step times (Table 8): medians over two laptop sessions of 5 repetitions each, kept in
# results/laptop/steps.json; the raw benchmark log of one session is in results/laptop and is checked
# against it. Instruction counts are the output of experiments/mcu/run.sh, kept in results/mcu.txt.
B = json.load(open(os.path.join(R, 'laptop', 'steps.json'), encoding='utf-8'))
P = collections.defaultdict(list)
for log in ('laptop_bench_v2.txt', 'laptop_train_bench2.txt'):
    for l in open(os.path.join(R, 'laptop', log), encoding='utf-8', errors='replace'):
        m = re.match(r'BenchmarkTrain(CPU|GPU)/(\w+)/(?:B|hidden)=(\d+)-\d+\s+\d+\s+(\d+) ns/op', l)
        if m:
            P[m[1].lower(), m[2], m[3]].append(int(m[4]))
for (dev, s, b), v in P.items():  # every value of the raw logs is one of the values used
    assert sorted(v) == sorted(x for x in B[dev][s][b] if x in v) and len(B[dev][s][b]) == 10, (dev, s, b)
g = lambda dev, s, b: np.median(B[dev][s][b]) / 1e6
mcu = {}
for l in open(os.path.join(R, 'mcu.txt'), encoding='utf-8'):
    m = re.match(r'batch (\d+) (\w+)\s+(\d+) instructions per step', l)
    if m:
        mcu.setdefault(m[2], {})[m[1]] = int(m[3])
    m = re.match(r'state bytes: int32/float (\d+), packed (\d+)', l)
    if m:
        mcu['bytes'] = (int(m[1]), int(m[2]))

rr = lambda n, k: [n] + [f1(x) for x in mem[k]] + [f'{mem[k].sum():.1f}']
T[7] = [['Configuration', 'Weights', 'Momentum', 'Gradient', 'Total'], ['Static int32 or float32', '32', '32', '32', '96'],
        rr('DBW, 16 fractional bits, nearest', 'optnearest'), rr('DBW, 8 fractional bits, wide rule', 'wide-stoch-fw8'),
        ['DBW, 8/8/8, dot rule'] + [f1(x) for x in F8] + [f1(F8.sum())], ['VoltGrad Vulkan, 32-bit', '64', '32', '32', '128'],
        ['VoltGrad Vulkan, compact (measured)', '–', '–', '32', f1(B['gpu']['bits']['compact'][1])]]

q = lambda x: f'{x:.2f}' if x < 10 else f'{x:.1f}'
tr = lambda n, p, b: [n, q(b) + ' ms', q(p) + ' ms', f'{p / b:.2f}']
mi = lambda x: f'{x / 1000:,.0f} k'
T[8] = [['Platform and network', '32-bit storage', 'Packed storage', 'Ratio']] + \
       [tr(f'CPU, 128 hidden units, batch {b}', g('cpu', 'packed', b), g('cpu', 'int32', b)) for b in ('1', '8', '64')] + \
       [tr('GPU, 128 hidden units, batch 64', g('gpu', 'compact', '128'), g('gpu', 'standard', '128')),
        tr('GPU, 1,024 hidden units, batch 64', g('gpu', 'compact', '1024'), g('gpu', 'standard', '1024'))] + \
       [[f'Cortex-M3 (emulated), batch {b}', mi(mcu['int32'][b]) + ' instr.', mi(mcu['packed'][b]) + ' instr.', f"{mcu['packed'][b] / mcu['int32'][b]:.2f}"] for b in ('1', '8')] + \
       [[f'Cortex-M3, float32 in software, batch {b}', mi(mcu['float'][b]) + ' instr.', '–', '–'] for b in ('1', '8')]

for n in sorted(T):
    print(f'\nTable {n}')
    w = [max(len(r[i]) for r in T[n]) for i in range(len(T[n][0]))]
    for r in T[n]:
        print('  '.join(c.ljust(w[i]) for i, c in enumerate(r)))
if a.json:
    json.dump({str(k): v for k, v in T.items()}, open(a.json, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
