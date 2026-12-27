package main

import (
	"fmt"
	"os"

	. "github.com/Trishvan/VoltGrad/voltgrad/core"
)

// mlp is a user model written against the public voltgrad/core interfaces.
type mlp struct{ a, b *LinearLayer }

func newMLP(in, hid, out int, w1, w2 []int64) *mlp {
	m := &mlp{NewLinearLayer("fc1", in, hid, 2, true), NewLinearLayer("fc2", hid, out, 2, true)}
	m.a.Weight.FromInt64Slice(w1)
	m.b.Weight.FromInt64Slice(w2)
	return m
}
func (m *mlp) Name() string          { return "verify-mlp" }
func (m *mlp) Layers() []LayerConfig { return nil }
func (m *mlp) Parameters() []*DynamicBitTensor {
	return []*DynamicBitTensor{m.a.Weight, m.a.Bias, m.b.Weight, m.b.Bias}
}
func (m *mlp) Gradients() []*DynamicBitTensor {
	return []*DynamicBitTensor{m.a.GradW, m.a.GradBias, m.b.GradW, m.b.GradBias}
}
func (m *mlp) ZeroGrad() { m.a.ZeroGrad(); m.b.ZeroGrad() }
func (m *mlp) BindGPU(hw *HardwareContext) error {
	if err := m.a.BindGPU(hw); err != nil {
		return err
	}
	return m.b.BindGPU(hw)
}
func (m *mlp) SyncToHost() error {
	if err := m.a.SyncToHost(); err != nil {
		return err
	}
	return m.b.SyncToHost()
}
func (m *mlp) FreeGPU() { m.a.FreeGPU(); m.b.FreeGPU() }
func (m *mlp) Forward(ctx *ComputeContext, x []int32) ([]int32, error) {
	return m.ForwardBatched(ctx, x, 1)
}
func (m *mlp) Backward(ctx *ComputeContext, d []int32) error { return m.BackwardBatched(ctx, d, 1) }
func (m *mlp) ForwardBatched(ctx *ComputeContext, x []int32, n int) ([]int32, error) {
	h, err := m.a.ForwardBatchedCtx(ctx, x, n, 16)
	if err != nil {
		return nil, err
	}
	ha := ReLU(h)
	ctx.SetScratch("x", x)
	ctx.SetScratch("h", h)
	ctx.SetScratch("ha", ha)
	return m.b.ForwardBatchedCtx(ctx, ha, n, 16)
}
func (m *mlp) BackwardBatched(ctx *ComputeContext, d []int32, n int) error {
	x, _ := ctx.GetScratch("x")
	h, _ := ctx.GetScratch("h")
	ha, _ := ctx.GetScratch("ha")
	dh, err := m.b.BackwardBatchedCtx(ctx, d, ha.([]int32), n, 16)
	if err != nil {
		return err
	}
	_, err = m.a.BackwardBatchedCtx(ctx, ReLUBackward(dh, h.([]int32)), x.([]int32), n, 16)
	return err
}

func runVerify(d *Data, epochs int) {
	verifyMode(d, epochs, "floor", RoundFloor)
	verifyMode(d, epochs, "nearest", RoundNearest)
}

func verifyMode(d *Data, epochs int, name string, rm RoundingMode) {
	fmt.Println("optimizer rounding:", name)
	os.Unsetenv("VOLTGRAD_FORCE_32BIT")
	c := Cfg{OptRound: name, Name: "verify", Kind: "int", Rule: "repo", Round: "floor", FW: 16, Policy: "dbw", LR: 131, Beta: 58982, Epochs: epochs, Batch: 32, Hidden: 32, Seed: 7}
	fast := trainInt(c, d)
	f1, f2 := initWeights(c.Seed, [3]int{d.Dim, c.Hidden, d.Classes})
	oc := OptimizerConfig{Type: OptimizerSGDMomentum, LearningRateQ16: int32(c.LR), MomentumBeta: int32(c.Beta), FractionalBits: 16, Rounding: rm}

	run := func(ctx *ComputeContext, m *mlp) {
		opt := NewDynamicBitOptimizer(oc, m)
		for ep := 0; ep < epochs; ep++ {
			ord := order(c.Seed, ep, d.NTrain)
			for b0 := 0; b0 < d.NTrain; b0 += c.Batch {
				b1 := min(b0+c.Batch, d.NTrain)
				n := b1 - b0
				x, y := make([]int32, 0, n*d.Dim), make([]int32, n*d.Classes)
				for i, idx := range ord[b0:b1] {
					x = append(x, d.TrX[idx*d.Dim:(idx+1)*d.Dim]...)
					y[i*d.Classes+int(d.TrY[idx])] = Q16One
				}
				m.ZeroGrad()
				p, err := m.ForwardBatched(ctx, x, n)
				chk(err)
				_, g, err := ComputeLoss(LossMSE, p, y, 16)
				chk(err)
				chk(m.BackwardBatched(ctx, g, n))
				_, err = opt.StepCtx(ctx, m)
				chk(err)
			}
		}
	}
	report := func(tag string, m *mlp) {
		h := hashParams(m)
		w := []int{}
		for _, p := range m.Parameters() {
			w = append(w, p.BitWidth())
		}
		fmt.Printf("%-10s hash=%s widths=%v identical=%v\n", tag, h, w, h == fast.Hash)
	}
	fmt.Printf("%-10s hash=%s widths=%v steps=%d acc=%.4f\n", "harness", fast.Hash, fast.Epochs_[epochs-1].WB, fast.Steps, fast.Epochs_[epochs-1].Acc)
	m := newMLP(d.Dim, c.Hidden, d.Classes, toFix(f1, 16), toFix(f2, 16))
	run(NewComputeContext(nil), m)
	report("core-cpu", m)

	for _, force32 := range []bool{false, true} {
		if force32 {
			os.Setenv("VOLTGRAD_FORCE_32BIT", "1")
		}
		hw, err := NewHardwareContext()
		if err != nil {
			fmt.Println("no Vulkan device:", err)
			return
		}
		gpu, err := NewGpuEngine(hw)
		chk(err)
		m = newMLP(d.Dim, c.Hidden, d.Classes, toFix(f1, 16), toFix(f2, 16))
		chk(m.BindGPU(hw))
		ctx := NewComputeContext(nil)
		ctx.SetGpuEngine(gpu)
		run(ctx, m)
		chk(m.SyncToHost())
		tag := "vulkan-64"
		if force32 {
			tag = "vulkan-32"
		}
		fmt.Printf("device: %s\n", hw.DeviceReport().DeviceName)
		report(tag, m)
		m.FreeGPU()
		gpu.Close()
		hw.Close()
	}
}

func hashParams(m *mlp) string {
	h := newHash()
	for _, p := range m.Parameters() {
		for _, v := range p.ToInt64Slice() {
			h.add(v)
		}
	}
	return h.String()
}

func chk(err error) {
	if err != nil {
		panic(err)
	}
}
