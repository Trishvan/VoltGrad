package packbench

import (
	"fmt"
	"math/rand"
	"testing"

	. "github.com/Trishvan/VoltGrad/voltgrad/core"
)

// layerI32 is LinearLayer with plain arrays: int32 weights and momentum, int32 gradients.
// Its loops mirror ForwardBatched, BackwardBatched and StepParamCPU, so the only
// difference from the packed version is the storage.
type layerI32 struct {
	in, out    int
	w, v, g    []int32
	bw, bv, bg []int32
}

func clamp(v int64) int32 { return int32(min(max(v, -1<<31), 1<<31-1)) }

func (l *layerI32) forward(x []int32, B int) []int32 {
	y := make([]int32, B*l.out)
	for r := 0; r < l.out; r++ {
		row := l.w[r*l.in : (r+1)*l.in]
		for b := 0; b < B; b++ {
			var s int64
			for c, v := range x[b*l.in : (b+1)*l.in] {
				s += int64(row[c]) * int64(v)
			}
			y[b*l.out+r] = clamp(s>>16 + int64(l.bw[r]))
		}
	}
	return y
}

func (l *layerI32) backward(d, x []int32, B int) []int32 {
	acc := make([]int64, B*l.in)
	for r := 0; r < l.out; r++ {
		row, g := l.w[r*l.in:(r+1)*l.in], l.g[r*l.in:(r+1)*l.in]
		for b := 0; b < B; b++ {
			dv := int64(d[b*l.out+r])
			if dv == 0 {
				continue
			}
			l.bg[r] += int32(dv)
			a := acc[b*l.in : (b+1)*l.in]
			for c, v := range x[b*l.in : (b+1)*l.in] {
				a[c] += dv * int64(row[c])
				g[c] += int32((dv * int64(v)) >> 16)
			}
		}
	}
	dx := make([]int32, len(acc))
	for i, v := range acc {
		dx[i] = clamp(v >> 16)
	}
	return dx
}

func (l *layerI32) step() {
	for _, t := range [][3][]int32{{l.w, l.v, l.g}, {l.bw, l.bv, l.bg}} {
		for i := range t[0] {
			nv := (58982*int64(t[1][i]) + 6554*int64(t[2][i]) + 32768) >> 16
			t[1][i] = int32(nv)
			t[0][i] -= int32((131*nv + 32768) >> 16)
		}
		clear(t[2])
	}
}

func dataset(in, out, B int) (x, y []int32) {
	r := rand.New(rand.NewSource(4))
	x, y = make([]int32, in*B), make([]int32, out*B)
	for i := range x {
		if r.Intn(2) == 0 { // half zeros, as in Fashion-MNIST
			x[i] = r.Int31n(65536)
		}
	}
	for b := 0; b < B; b++ {
		y[b*out+r.Intn(out)] = Q16One
	}
	return
}

func initLayer(in, out int, seed int64) (*LinearLayer, *layerI32) {
	r := rand.New(rand.NewSource(seed))
	a := NewLinearLayer("l", in, out, 2, true)
	b := &layerI32{in: in, out: out}
	for _, p := range []*[]int32{&b.w, &b.v, &b.g} {
		*p = make([]int32, in*out)
	}
	for _, p := range []*[]int32{&b.bw, &b.bv, &b.bg} {
		*p = make([]int32, out)
	}
	for i := range b.w {
		b.w[i] = r.Int31n(4681) - 2340 // +-1/28 in Q16
	}
	a.Weight.FromInt32Slice(b.w)
	return a, b
}

type net struct{ a, b *LinearLayer }

func (m *net) Name() string          { return "net" }
func (m *net) Layers() []LayerConfig { return nil }
func (m *net) Parameters() []*DynamicBitTensor {
	return []*DynamicBitTensor{m.a.Weight, m.a.Bias, m.b.Weight, m.b.Bias}
}
func (m *net) Gradients() []*DynamicBitTensor {
	return []*DynamicBitTensor{m.a.GradW, m.a.GradBias, m.b.GradW, m.b.GradBias}
}
func (m *net) ZeroGrad()                                         { m.a.ZeroGrad(); m.b.ZeroGrad() }
func (m *net) Forward(*ComputeContext, []int32) ([]int32, error) { return nil, nil }
func (m *net) Backward(*ComputeContext, []int32) error           { return nil }

func (m *net) train(ctx *ComputeContext, o *DynamicBitOptimizer, x, y []int32, B int) error {
	m.ZeroGrad()
	h, err := m.a.ForwardBatchedCtx(ctx, x, B, 16)
	if err != nil {
		return err
	}
	ha := ReLU(h)
	p, err := m.b.ForwardBatchedCtx(ctx, ha, B, 16)
	if err != nil {
		return err
	}
	for i := range p {
		p[i] -= y[i]
	}
	dh, err := m.b.BackwardBatchedCtx(ctx, p, ha, B, 16)
	if err != nil {
		return err
	}
	if _, err = m.a.BackwardBatchedCtx(ctx, ReLUBackward(dh, h), x, B, 16); err != nil {
		return err
	}
	_, err = o.StepCtx(ctx, m)
	return err
}

var cfg = OptimizerConfig{Type: OptimizerSGDMomentum, LearningRateQ16: 131, MomentumBeta: 58982, FractionalBits: 16, Rounding: RoundNearest}

// BenchmarkTrainCPU times a full training step (forward, backward, momentum) on one core.
func BenchmarkTrainCPU(b *testing.B) {
	for _, B := range []int{1, 8, 64} {
		const in, hid, out = 784, 128, 10
		x, y := dataset(in, out, B)
		a1, a2 := initLayer(in, hid, 1)
		b1, b2 := initLayer(hid, out, 2)
		m := &net{a1, b1}
		o := NewDynamicBitOptimizer(cfg, m)
		b.Run(fmt.Sprintf("packed/B=%d", B), func(b *testing.B) {
			ctx := NewComputeContext(nil)
			for i := 0; i < b.N; i++ {
				if err := m.train(ctx, o, x, y, B); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportMetric(float64(a1.Weight.BitWidth()), "w-bits")
		})
		b.Run(fmt.Sprintf("int32/B=%d", B), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				h := a2.forward(x, B)
				ha := ReLU(h)
				p := b2.forward(ha, B)
				for i := range p {
					p[i] -= y[i]
				}
				a2.backward(ReLUBackward(b2.backward(p, ha, B), h), x, B)
				a2.step()
				b2.step()
			}
		})
	}
}

// TestInt32BaselineIsTheSameModel makes sure that the two benchmarks train identical weights.
func TestInt32BaselineIsTheSameModel(t *testing.T) {
	const in, hid, out, B = 784, 32, 10, 16
	x, y := dataset(in, out, B)
	a1, a2 := initLayer(in, hid, 1)
	b1, b2 := initLayer(hid, out, 2)
	m := &net{a1, b1}
	o := NewDynamicBitOptimizer(cfg, m)
	for s := 0; s < 30; s++ {
		if err := m.train(NewComputeContext(nil), o, x, y, B); err != nil {
			t.Fatal(err)
		}
		h := a2.forward(x, B)
		ha := ReLU(h)
		p := b2.forward(ha, B)
		for i := range p {
			p[i] -= y[i]
		}
		a2.backward(ReLUBackward(b2.backward(p, ha, B), h), x, B)
		a2.step()
		b2.step()
	}
	for i, w := range a2.w {
		if a1.Weight.GetInt32(i) != w {
			t.Fatalf("weight %d: packed %d, int32 %d", i, a1.Weight.GetInt32(i), w)
		}
	}
}

// BenchmarkTrainGPU times the same step on the 32-bit Vulkan path with the standard and
// the compact layout, and reports the device memory of weights, gradients and momentum.
func BenchmarkTrainGPU(b *testing.B) {
	hw, err := NewHardwareContextWithOptions(HardwareOptions{Force32Bit: true})
	if err != nil {
		b.Skipf("no Vulkan device: %v", err)
	}
	defer hw.Close()
	gpu, err := NewGpuEngine(hw)
	if err != nil {
		b.Fatal(err)
	}
	defer gpu.Close()
	b.Logf("device: %s", hw.DeviceReport().DeviceName)
	const B = 64
	for _, hid := range []int{128, 1024} {
		for _, compact := range []bool{false, true} {
			name := map[bool]string{false: "standard", true: "compact"}[compact]
			const in, out = 784, 10
			x, y := dataset(in, out, B)
			l1, _ := initLayer(in, hid, 1)
			l2, _ := initLayer(hid, out, 2)
			m := &net{l1, l2}
			bind := (*LinearLayer).BindGPU
			if compact {
				bind = (*LinearLayer).BindGPUCompact
			}
			if bind(l1, hw) != nil || bind(l2, hw) != nil {
				b.Fatal("bind failed")
			}
			o := NewDynamicBitOptimizer(cfg, m)
			ctx := NewComputeContext(nil)
			ctx.SetGpuEngine(gpu)
			b.Run(fmt.Sprintf("%s/hidden=%d", name, hid), func(b *testing.B) {
				for i := 0; i < b.N; i++ {
					if err := m.train(ctx, o, x, y, B); err != nil {
						b.Fatal(err)
					}
				}
				n := float64(l1.Weight.Len() + l2.Weight.Len())
				b.ReportMetric(8*float64(l1.GpuWeight.DeviceBytes()+l2.GpuWeight.DeviceBytes())/n, "bits/param")
			})
			l1.FreeGPU()
			l2.FreeGPU()
		}
	}
}
