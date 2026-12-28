// Command dbwstudy runs the controlled comparisons reported in the DBW paper.
//
// It trains one-hidden-layer ReLU networks with the integer arithmetic of
// voltgrad/core and changes one factor at a time: the storage policy (static
// 32-bit, DBW, saturating), the rounding rule, and the number of fractional
// bits. Values are held unpacked for speed; -verify proves that the default
// rule reproduces voltgrad/core bit for bit.
package main

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"hash/fnv"
	"math"
	"math/rand"
	"os"
	"runtime"
	"strings"
	"sync"
	"time"
)

type Data struct {
	Name          string
	Dim, Classes  int
	TrX, TeX      []int32 // Q16, row major
	TrY, TeY      []uint8
	NTrain, NTest int
}

// load reads the flat binary written by prepare.py:
// int32 ntrain, ntest, dim, classes; then uint8 pixels and labels, scale int32.
func load(path string) *Data {
	b, err := os.ReadFile(path)
	if err != nil {
		panic(err)
	}
	h := make([]int, 5)
	for i := range h {
		h[i] = int(int32(binary.LittleEndian.Uint32(b[4*i:])))
	}
	d := &Data{Name: path, NTrain: h[0], NTest: h[1], Dim: h[2], Classes: h[3]}
	scale := int64(h[4])
	p := b[20:]
	conv := func(n int) []int32 {
		out := make([]int32, n)
		for i := range out {
			out[i] = int32((int64(p[i]) * 65536) / scale)
		}
		p = p[n:]
		return out
	}
	lab := func(n int) []uint8 {
		o := append([]uint8{}, p[:n]...)
		p = p[n:]
		return o
	}
	d.TrX = conv(d.NTrain * d.Dim)
	d.TrY = lab(d.NTrain)
	d.TeX = conv(d.NTest * d.Dim)
	d.TeY = lab(d.NTest)
	return d
}

type Cfg struct {
	Name     string `json:"name"`
	Kind     string `json:"kind"`         // int | float | qat
	Rule     string `json:"rule"`         // repo: shift each product to Q16 (voltgrad/core); wide: sum raw Q32 products, shift once; dot: round each sample's gradient once to QG bits
	Round    string `json:"round"`        // floor | nearest | stoch
	OptRound string `json:"opt_round"`    // overrides Round in the optimizer step only
	FW       uint   `json:"fw"`           // fractional bits of the stored weights
	QV       uint   `json:"qv,omitempty"` // rule dot: fractional bits of the momentum
	QG       uint   `json:"qg,omitempty"` // rule dot: fractional bits of the gradient sums
	Policy   string `json:"policy"`       // static32 | dbw | sat
	Sat      int    `json:"sat"`          // width for policy sat, or weight bits for qat
	LR       int64  `json:"lr_q16"`
	Beta     int64  `json:"beta_q16"`
	Epochs   int    `json:"epochs"`
	Batch    int    `json:"batch"`
	Hidden   int    `json:"hidden"`
	Seed     int64  `json:"seed"`
}

type Event struct {
	Step int `json:"step"`
	P    int `json:"p"`
	From int `json:"from"`
	To   int `json:"to"`
}

type EpochRec struct {
	Acc   float64   `json:"acc"`
	WB    []int     `json:"wbits"`
	VB    []int     `json:"vbits"`
	GB    []int     `json:"gbits"`
	VMax  []int     `json:"vmax,omitempty"` // widest momentum buffer up to this epoch
	Loss  float64   `json:"loss"`
	MeanW []float64 `json:"mean_w"`
}

type Result struct {
	Cfg
	Data     string     `json:"data"`
	Params   []int      `json:"params"`
	Epochs_  []EpochRec `json:"ep"`
	Events   []Event    `json:"events"`
	InitBits []int      `json:"init_bits"`
	Steps    int        `json:"steps"`
	AvgBits  float64    `json:"avg_weight_bits_over_training"`
	Clips    int64      `json:"clips"`
	Hash     string     `json:"hash"`
	Sec      float64    `json:"sec"`
}

func bitsNeeded(v int64) int {
	if v < 0 {
		v = ^v
	}
	n := 1
	for v != 0 {
		n++
		v >>= 1
	}
	if n < 2 {
		n = 2
	}
	return n
}

func widthOf(a []int64) int {
	var o int64
	for _, v := range a {
		if v < 0 {
			v = ^v
		}
		o |= v
	}
	return bitsNeeded(o)
}

type xs struct{ s uint64 }

func (x *xs) next() uint64 {
	x.s ^= x.s << 13
	x.s ^= x.s >> 7
	x.s ^= x.s << 17
	return x.s
}

func shr(v int64, s uint, mode int, r *xs) int64 {
	if s == 0 {
		return v
	}
	switch mode {
	case 1:
		return (v + int64(1)<<(s-1)) >> s
	case 2:
		return (v + int64(r.next()>>(64-s))) >> s
	}
	return v >> s
}

func clamp32(v int64) int32 {
	if v > math.MaxInt32 {
		return math.MaxInt32
	}
	if v < math.MinInt32 {
		return math.MinInt32
	}
	return int32(v)
}

// initWeights draws U(-1/sqrt(in), 1/sqrt(in)); all methods share it for a seed.
func initWeights(seed int64, dims [3]int) (a, b []float64) {
	r := rand.New(rand.NewSource(seed))
	mk := func(out, in int) []float64 {
		w := make([]float64, out*in)
		s := 1 / math.Sqrt(float64(in))
		for i := range w {
			w[i] = (2*r.Float64() - 1) * s
		}
		return w
	}
	return mk(dims[1], dims[0]), mk(dims[2], dims[1])
}

func order(seed int64, ep, n int) []int {
	return rand.New(rand.NewSource(seed*1000 + int64(ep))).Perm(n)
}

func toFix(w []float64, fw uint) []int64 {
	o := make([]int64, len(w))
	for i, v := range w {
		o[i] = int64(math.Round(v * float64(int64(1)<<fw)))
	}
	return o
}

func trainInt(c Cfg, d *Data) Result {
	t0 := time.Now()
	in, hid, out := d.Dim, c.Hidden, d.Classes
	f1, f2 := initWeights(c.Seed, [3]int{in, hid, out})
	W := [][]int64{toFix(f1, c.FW), make([]int64, hid), toFix(f2, c.FW), make([]int64, out)}
	V, G := make([][]int64, 4), make([][]int64, 4)
	res := Result{Cfg: c, Data: d.Name}
	total := 0
	wb := make([]int, 4)
	if c.Policy == "sat" { // the initial values have to fit the container too
		l := int64(1) << (c.Sat - 1)
		for i := range W {
			for j, v := range W[i] {
				W[i][j] = max(-l, min(l-1, v))
			}
		}
	}
	for i := range W {
		V[i] = make([]int64, len(W[i]))
		G[i] = make([]int64, len(W[i]))
		wb[i] = widthOf(W[i])
		res.Params = append(res.Params, len(W[i]))
		total += len(W[i])
	}
	res.InitBits = append([]int{}, wb...)
	modes := map[string]int{"floor": 0, "nearest": 1, "stoch": 2}
	mode := modes[c.Round]
	om := mode
	if c.OptRound != "" {
		om = modes[c.OptRound]
	}
	wide, dot := c.Rule == "wide", c.Rule == "dot"
	rng := &xs{uint64(c.Seed)*0x9E3779B97F4A7C15 + 12345}
	up := 16 - c.FW // bias alignment to the Q16 activations

	nz := make([]int, 0, in)
	h, ha := make([]int32, hid), make([]int64, hid)
	o := make([]int32, out)
	do, dh := make([]int64, out), make([]int64, hid)

	forward := func(x []int32) {
		nz = nz[:0]
		for j, v := range x {
			if v != 0 {
				nz = append(nz, j)
			}
		}
		for r := 0; r < hid; r++ {
			row := W[0][r*in : r*in+in]
			var s int64
			for _, j := range nz {
				s += row[j] * int64(x[j])
			}
			h[r] = clamp32(shr(s, c.FW, mode, rng) + W[1][r]<<up)
			if h[r] > 0 {
				ha[r] = int64(h[r])
			} else {
				ha[r] = 0
			}
		}
		for r := 0; r < out; r++ {
			row := W[2][r*hid : r*hid+hid]
			var s int64
			for j, v := range ha {
				s += row[j] * v
			}
			o[r] = clamp32(shr(s, c.FW, mode, rng) + W[3][r]<<up)
		}
	}
	addGrad := func(g []int64, dv, xv int64) int64 {
		if wide {
			return dv * xv
		}
		if dot {
			return shr(dv*xv, 32-c.QG, mode, rng)
		}
		return shr(dv*xv, 16, mode, rng)
	}
	one := int64(65536)
	lo, hi := int64(math.MinInt32), int64(math.MaxInt32)
	if c.Policy == "sat" {
		lo, hi = -(int64(1) << (c.Sat - 1)), int64(1)<<(c.Sat-1)-1
	}
	if c.Policy == "dbw" {
		lo, hi = math.MinInt64, math.MaxInt64
	}
	var bitSteps float64
	step := 0
	gmax, vmax := make([]int, 4), make([]int, 4)
	for ep := 0; ep < c.Epochs; ep++ {
		ord := order(c.Seed, ep, d.NTrain)
		var loss float64
		for b0 := 0; b0 < d.NTrain; b0 += c.Batch {
			b1 := b0 + c.Batch
			if b1 > d.NTrain {
				b1 = d.NTrain
			}
			for i := range G {
				clear(G[i])
			}
			for _, idx := range ord[b0:b1] {
				x := d.TrX[idx*in : idx*in+in]
				forward(x)
				for r := range do {
					t := int64(0)
					if int(d.TrY[idx]) == r {
						t = one
					}
					do[r] = int64(o[r]) - t
					loss += float64(do[r]) * float64(do[r]) / (65536. * 65536.)
				}
				// output layer
				for j := range dh {
					dh[j] = 0
				}
				for r := 0; r < out; r++ {
					if wide {
						G[3][r] += do[r] << 16
					} else {
						G[3][r] += do[r]
					}
					row := W[2][r*hid : r*hid+hid]
					gr := G[2][r*hid : r*hid+hid]
					dv := do[r]
					for j := range row {
						dh[j] += dv * row[j]
						if dv != 0 && ha[j] != 0 {
							gr[j] += addGrad(gr, dv, ha[j])
						}
					}
				}
				for r := 0; r < hid; r++ {
					dv := int64(0)
					if h[r] > 0 {
						dv = int64(clamp32(shr(dh[r], c.FW, mode, rng)))
					}
					if dv == 0 {
						continue
					}
					if wide {
						G[1][r] += dv << 16
					} else {
						G[1][r] += dv
					}
					gr := G[0][r*in : r*in+in]
					if wide {
						for _, j := range nz {
							gr[j] += dv * int64(x[j])
						}
					} else if dot {
						for _, j := range nz {
							gr[j] += shr(dv*int64(x[j]), 32-c.QG, mode, rng)
						}
					} else if mode == 0 {
						for _, j := range nz {
							gr[j] += (dv * int64(x[j])) >> 16
						}
					} else {
						for _, j := range nz {
							gr[j] += shr(dv*int64(x[j]), 16, mode, rng)
						}
					}
				}
			}
			sshift := uint(16)
			if wide {
				sshift = 48 - c.FW
			}
			for i := range W {
				w, v, g := W[i], V[i], G[i]
				if dot {
					gq := c.QG
					if i&1 == 1 {
						gq = 16 // bias gradients are plain sums of Q16 errors
					}
					a, b := uint(0), uint(0) // aligns momentum and gradient before the shift
					if gq > c.QV {
						b = gq - c.QV
					} else {
						a = c.QV - gq
					}
					for j := range w {
						v[j] = shr((c.Beta*v[j])<<b+((one-c.Beta)*g[j])<<a, 16+b, om, rng)
						w[j] = max(lo, min(hi, w[j]-shr(c.LR*v[j], 16+c.QV-c.FW, om, rng)))
					}
				}
				for j := range w {
					if dot {
						break
					}
					nv := shr(c.Beta*v[j]+(one-c.Beta)*g[j], 16, om, rng)
					v[j] = nv
					nw := w[j] - shr(c.LR*nv, sshift, om, rng)
					if nw > hi {
						nw = hi
						res.Clips++
					} else if nw < lo {
						nw = lo
						res.Clips++
					}
					w[j] = nw
				}
				nb := widthOf(w)
				if nb > wb[i] {
					res.Events = append(res.Events, Event{step, i, wb[i], nb})
					wb[i] = nb
				}
				bitSteps += float64(wb[i]) * float64(len(w))
				vmax[i] = max(vmax[i], widthOf(v))
				if gb := widthOf(g); gb > gmax[i] {
					gmax[i] = gb
				}
			}
			step++
		}
		ok := 0
		for t := 0; t < d.NTest; t++ {
			forward(d.TeX[t*in : t*in+in])
			best := 0
			for r := range o {
				if o[r] > o[best] {
					best = r
				}
			}
			if best == int(d.TeY[t]) {
				ok++
			}
		}
		rec := EpochRec{Acc: float64(ok) / float64(d.NTest), Loss: loss / float64(d.NTrain), WB: append([]int{}, wb...), GB: append([]int{}, gmax...), VMax: append([]int{}, vmax...)}
		for i := range W {
			rec.VB = append(rec.VB, widthOf(V[i]))
			var m float64
			for _, v := range W[i] {
				m += float64(v)
			}
			rec.MeanW = append(rec.MeanW, m/float64(len(W[i]))/float64(int64(1)<<c.FW))
		}
		res.Epochs_ = append(res.Epochs_, rec)
	}
	res.Steps = step
	res.AvgBits = bitSteps / float64(step) / float64(total)
	hs := fnv.New64a()
	var buf [8]byte
	for i := range W {
		for _, v := range W[i] {
			binary.LittleEndian.PutUint64(buf[:], uint64(v))
			hs.Write(buf[:])
		}
	}
	res.Hash = fmt.Sprintf("%016x", hs.Sum64())
	res.Sec = time.Since(t0).Seconds()
	return res
}

// trainFloat is the float32 reference; with kind qat the forward and backward
// passes use per-tensor symmetric fake-quantised weights and a straight-through
// estimator, with float32 master weights.
func trainFloat(c Cfg, d *Data) Result {
	t0 := time.Now()
	in, hid, out := d.Dim, c.Hidden, d.Classes
	f1, f2 := initWeights(c.Seed, [3]int{in, hid, out})
	cv := func(a []float64) []float32 {
		o := make([]float32, len(a))
		for i := range a {
			o[i] = float32(a[i])
		}
		return o
	}
	W := [][]float32{cv(f1), make([]float32, hid), cv(f2), make([]float32, out)}
	Q := [][]float32{make([]float32, len(W[0])), nil, make([]float32, len(W[2])), nil}
	V, G := make([][]float32, 4), make([][]float32, 4)
	res := Result{Cfg: c, Data: d.Name}
	for i := range W {
		V[i] = make([]float32, len(W[i]))
		G[i] = make([]float32, len(W[i]))
		res.Params = append(res.Params, len(W[i]))
	}
	quant := func() {
		for _, i := range []int{0, 2} {
			if c.Kind != "qat" {
				copy(Q[i], W[i])
				continue
			}
			var m float32
			for _, v := range W[i] {
				if v < 0 {
					v = -v
				}
				if v > m {
					m = v
				}
			}
			s := m / float32(int(1)<<(c.Sat-1)-1)
			for j, v := range W[i] {
				Q[i][j] = float32(math.RoundToEven(float64(v/s))) * s
			}
		}
	}
	lr, beta := float32(c.LR)/65536, float32(c.Beta)/65536
	h, ha, o, do, dh := make([]float32, hid), make([]float32, hid), make([]float32, out), make([]float32, out), make([]float32, hid)
	X := make([]float32, in)
	nz := make([]int, 0, in)
	forward := func(x []int32) {
		nz = nz[:0]
		for j, v := range x {
			X[j] = float32(v) / 65536
			if v != 0 {
				nz = append(nz, j)
			}
		}
		for r := 0; r < hid; r++ {
			row := Q[0][r*in : r*in+in]
			s := W[1][r]
			for _, j := range nz {
				s += row[j] * X[j]
			}
			h[r] = s
			ha[r] = max(s, 0)
		}
		for r := 0; r < out; r++ {
			row := Q[2][r*hid : r*hid+hid]
			s := W[3][r]
			for j, v := range ha {
				s += row[j] * v
			}
			o[r] = s
		}
	}
	for ep := 0; ep < c.Epochs; ep++ {
		ord := order(c.Seed, ep, d.NTrain)
		var loss float64
		for b0 := 0; b0 < d.NTrain; b0 += c.Batch {
			b1 := min(b0+c.Batch, d.NTrain)
			for i := range G {
				clear(G[i])
			}
			quant()
			for _, idx := range ord[b0:b1] {
				forward(d.TrX[idx*in : idx*in+in])
				clear(dh)
				for r := range do {
					t := float32(0)
					if int(d.TrY[idx]) == r {
						t = 1
					}
					do[r] = o[r] - t
					loss += float64(do[r] * do[r])
					G[3][r] += do[r]
					row, gr := Q[2][r*hid:r*hid+hid], G[2][r*hid:r*hid+hid]
					for j := range row {
						dh[j] += do[r] * row[j]
						gr[j] += do[r] * ha[j]
					}
				}
				for r := 0; r < hid; r++ {
					if h[r] <= 0 {
						continue
					}
					G[1][r] += dh[r]
					gr := G[0][r*in : r*in+in]
					for _, j := range nz {
						gr[j] += dh[r] * X[j]
					}
				}
			}
			for i := range W {
				for j := range W[i] {
					V[i][j] = beta*V[i][j] + (1-beta)*G[i][j]
					W[i][j] -= lr * V[i][j]
				}
			}
			res.Steps++
		}
		quant()
		ok := 0
		for t := 0; t < d.NTest; t++ {
			forward(d.TeX[t*in : t*in+in])
			best := 0
			for r := range o {
				if o[r] > o[best] {
					best = r
				}
			}
			if best == int(d.TeY[t]) {
				ok++
			}
		}
		res.Epochs_ = append(res.Epochs_, EpochRec{Acc: float64(ok) / float64(d.NTest), Loss: loss / float64(d.NTrain)})
	}
	res.Sec = time.Since(t0).Seconds()
	return res
}

func main() {
	data := flag.String("data", "", "dataset file from prepare.py")
	cfgs := flag.String("cfgs", "", "JSON lines file of configurations")
	out := flag.String("out", "", "JSON lines output")
	verify := flag.Bool("verify", false, "check bit equality with voltgrad/core (CPU, and Vulkan if present)")
	epochs := flag.Int("epochs", 2, "epochs for -verify")
	flag.Parse()
	d := load(*data)
	if *verify {
		runVerify(d, *epochs)
		return
	}
	f, err := os.Open(*cfgs)
	if err != nil {
		panic(err)
	}
	of, err := os.OpenFile(*out, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		panic(err)
	}
	jobs := make(chan Cfg)
	var wg sync.WaitGroup
	var mu sync.Mutex
	for i := 0; i < runtime.NumCPU(); i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for c := range jobs {
				var r Result
				if c.Kind == "int" {
					r = trainInt(c, d)
				} else {
					r = trainFloat(c, d)
				}
				b, _ := json.Marshal(r)
				mu.Lock()
				of.Write(append(b, '\n'))
				fmt.Printf("%s %s seed=%d acc=%.4f %.0fs\n", d.Name, c.Name, c.Seed, r.Epochs_[len(r.Epochs_)-1].Acc, r.Sec)
				mu.Unlock()
			}
		}()
	}
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		if strings.TrimSpace(sc.Text()) == "" {
			continue
		}
		var c Cfg
		if err := json.Unmarshal(sc.Bytes(), &c); err != nil {
			panic(err)
		}
		jobs <- c
	}
	close(jobs)
	wg.Wait()
}
