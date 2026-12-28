package test

import (
	"math"
	"math/rand"
	"testing"

	. "github.com/Trishvan/VoltGrad/voltgrad/core"
)

// PackRange and UnpackRange must agree with Get and Set at every width and offset.
func TestPackUnpackRange(t *testing.T) {
	rng := rand.New(rand.NewSource(5))
	for k := 2; k <= 64; k++ {
		n := 41
		a := NewDynamicBitTensor([]int{n}, k)
		for i := 0; i < n; i++ {
			a.Set(i, int64(rng.Uint64())>>(64-k))
		}
		b := a.Clone()
		for try := 0; try < 20; try++ {
			s := rng.Intn(n)
			src := make([]int64, rng.Intn(n-s)+1)
			for i := range src {
				src[i] = int64(rng.Uint64()) >> (64 - k)
				a.Set(s+i, src[i])
			}
			b.PackRange(src, s)
			got := make([]int64, n)
			b.UnpackRange(got, 0)
			for i := range got {
				if got[i] != a.Get(i) || b.Get(i) != a.Get(i) {
					t.Fatalf("width %d elem %d: range %d, get %d, want %d", k, i, got[i], b.Get(i), a.Get(i))
				}
			}
		}
	}
	c := NewDynamicBitTensor([]int{3}, 2)
	c.PackRange([]int64{1, math.MinInt32, 5}, 0)
	if c.BitWidth() != 32 || c.Get(0) != 1 || c.Get(1) != math.MinInt32 || c.Get(2) != 5 {
		t.Fatalf("PackRange widened wrongly: %d bits, %v", c.BitWidth(), c.ToInt64Slice())
	}
}

// The row-cached batched CPU path must equal the per-sample reference.
func TestBatchedCPUEqualsPerSample(t *testing.T) {
	rng := rand.New(rand.NewSource(6))
	const in, out, batch = 37, 11, 9
	mk := func() *LinearLayer { return NewLinearLayer("l", in, out, 2, true) }
	a, b := mk(), mk()
	for i := 0; i < in*out; i++ {
		v := rng.Int63n(1<<18) - 1<<17
		a.Weight.Set(i, v)
		b.Weight.Set(i, v)
	}
	x, d := make([]int32, in*batch), make([]int32, out*batch)
	for i := range x {
		x[i] = rng.Int31n(1<<17) - 1<<16
	}
	for i := range d {
		if rng.Intn(4) > 0 {
			d[i] = rng.Int31n(1<<17) - 1<<16
		}
	}
	y, err := b.ForwardBatched(x, batch, 16)
	if err != nil {
		t.Fatal(err)
	}
	dx, err := b.BackwardBatched(d, x, batch, 16)
	if err != nil {
		t.Fatal(err)
	}
	for s := 0; s < batch; s++ {
		ys, _ := a.Forward(x[s*in:(s+1)*in], 16)
		dxs, _ := a.Backward(d[s*out:(s+1)*out], x[s*in:(s+1)*in], 16)
		for i := range ys {
			if ys[i] != y[s*out+i] {
				t.Fatalf("forward sample %d out %d: %d != %d", s, i, y[s*out+i], ys[i])
			}
		}
		for i := range dxs {
			if dxs[i] != dx[s*in+i] {
				t.Fatalf("dX sample %d in %d: %d != %d", s, i, dx[s*in+i], dxs[i])
			}
		}
	}
	for i := 0; i < in*out; i++ {
		if a.GradW.Get(i) != b.GradW.Get(i) {
			t.Fatalf("gradW %d: %d != %d", i, b.GradW.Get(i), a.GradW.Get(i))
		}
	}
	for i := 0; i < out; i++ {
		if a.GradBias.Get(i) != b.GradBias.Get(i) {
			t.Fatalf("gradBias %d differs", i)
		}
	}
}

// Compact GPU tensors must follow the CPU reference bit for bit while they widen.
func TestCompactOptimizerParity(t *testing.T) {
	hw, err := NewHardwareContextWithOptions(HardwareOptions{Force32Bit: true})
	if err != nil {
		t.Skipf("Skipping Vulkan test: %v", err)
	}
	defer hw.Close()
	gpu, err := NewGpuEngine(hw)
	if err != nil {
		t.Fatal(err)
	}
	defer gpu.Close()
	rng := rand.New(rand.NewSource(9))
	for trial := 0; trial < 6; trial++ {
		const n = 5000
		cfg := OptimizerConfig{Type: OptimizerType(trial % 3), LearningRateQ16: 3000, MomentumBeta: 58982,
			WeightDecayQ16: int32(trial/3) * 40, FractionalBits: 16, Rounding: RoundingMode(trial % 2)}
		p, v := NewDynamicBitTensor([]int{n}, 2), NewDynamicBitTensor([]int{n}, 2)
		q := p.Clone()
		pt, err := NewCompactGpuTensor(hw, q)
		if err != nil {
			t.Fatal(err)
		}
		opt := NewDynamicBitOptimizerWithVelocities(cfg, nil)
		g := make([]int32, n)
		first := pt.DeviceBytes()
		for step := 0; step < 25; step++ {
			gt := NewDynamicBitTensor([]int{n}, 2)
			for i := range g {
				g[i] = rng.Int31n(2<<(step/2+4)) - 1<<(step/2+4)
				gt.Set(i, int64(g[i]))
			}
			if err := pt.BufferGrad().WriteInt32(g); err != nil {
				t.Fatal(err)
			}
			opt.StepParamCPU(0, p, gt, v)
			k, err := gpu.OptimizerStepCompact(pt, cfg)
			if err != nil {
				t.Fatal(err)
			}
			q.SetBitWidth(k)
			if err := pt.SyncToHost(); err != nil {
				t.Fatal(err)
			}
			if q.BitWidth() != p.BitWidth() {
				t.Fatalf("trial %d step %d: width %d, want %d", trial, step, q.BitWidth(), p.BitWidth())
			}
			for i := 0; i < n; i++ {
				if q.Get(i) != p.Get(i) {
					t.Fatalf("trial %d step %d elem %d: GPU %d, CPU %d", trial, step, i, q.Get(i), p.Get(i))
				}
			}
		}
		t.Logf("trial %d: %d -> %d bytes, int32 training state would be %d", trial, first, pt.DeviceBytes(), 12*n)
		pt.Free()
	}
}
