package test

import (
	"math/rand"
	"testing"

	. "github.com/Trishvan/VoltGrad/voltgrad/core"
)

// One negative gradient followed by zeros must not keep moving a weight.
func TestNearestRoundingStopsMomentumDrift(t *testing.T) {
	run := func(r RoundingMode) int64 {
		cfg := OptimizerConfig{Type: OptimizerSGDMomentum, LearningRateQ16: 655, MomentumBeta: 58982, FractionalBits: 16, Rounding: r}
		p, g, v := NewDynamicBitTensor([]int{1}, 2), NewDynamicBitTensor([]int{1}, 2), NewDynamicBitTensor([]int{1}, 2)
		opt := NewDynamicBitOptimizerWithVelocities(cfg, [][]*DynamicBitTensor{{v}})
		m := &singleTensorModel{param: p, grad: g}
		g.Set(0, -1000)
		for i := 0; i < 10000; i++ {
			if _, err := opt.Step(m); err != nil {
				t.Fatal(err)
			}
			g.Set(0, 0)
		}
		return p.Get(0)
	}
	if w := run(RoundFloor); w < 9000 {
		t.Fatalf("floor rounding no longer shows the documented drift: w=%d", w)
	}
	if w := run(RoundNearest); w > 20 {
		t.Fatalf("nearest rounding drifted to %d", w)
	}
}

// Nearest rounding must match the CPU reference bit for bit on both GPU paths.
func TestNearestRoundingParity(t *testing.T) {
	for _, force32 := range []bool{false, true} {
		hw, err := NewHardwareContextWithOptions(HardwareOptions{Force32Bit: force32})
		if err != nil {
			t.Skipf("Skipping Vulkan test: %v", err)
		}
		gpu, err := NewGpuEngine(hw)
		if err != nil {
			t.Fatal(err)
		}
		rng := rand.New(rand.NewSource(3))
		for trial := 0; trial < 30; trial++ {
			n := 200
			p, g, v := NewDynamicBitTensor([]int{n}, 2), NewDynamicBitTensor([]int{n}, 2), NewDynamicBitTensor([]int{n}, 2)
			for i := 0; i < n; i++ {
				p.Set(i, rng.Int63n(1<<20)-1<<19)
				g.Set(i, rng.Int63n(1<<18)-1<<17)
				v.Set(i, rng.Int63n(1<<18)-1<<17)
			}
			cfg := OptimizerConfig{Type: OptimizerType(trial % 3), LearningRateQ16: int32(1 + rng.Intn(9000)), MomentumBeta: 58982,
				WeightDecayQ16: int32(rng.Intn(500)), FractionalBits: 16, Rounding: RoundNearest}
			pc, vc := p.Clone(), v.Clone()
			NewDynamicBitOptimizerWithVelocities(cfg, nil).StepParamCPU(0, pc, g, vc)
			if _, err := gpu.OptimizerStep(p, g, v, cfg); err != nil {
				t.Fatal(err)
			}
			for i := 0; i < n; i++ {
				if p.Get(i) != pc.Get(i) || v.Get(i) != vc.Get(i) {
					t.Fatalf("force32=%v trial %d elem %d: GPU w=%d v=%d, CPU w=%d v=%d", force32, trial, i, p.Get(i), v.Get(i), pc.Get(i), vc.Get(i))
				}
			}
		}
		gpu.Close()
		hw.Close()
	}
}

// A weight that crosses the 32-bit limit during a step used to wrap on the 32-bit path.
func Test32BitPathCrossingWidth32(t *testing.T) {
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
	cfg := OptimizerConfig{Type: OptimizerSGD, LearningRateQ16: 65536, FractionalBits: 16}
	p := NewDynamicBitTensor([]int{2}, 32)
	p.Set(0, 1<<31-1)
	p.Set(1, 5)
	g := NewDynamicBitTensor([]int{2}, 16)
	g.Set(0, -1000)
	g.Set(1, -1000)
	v := NewDynamicBitTensor([]int{2}, 2)
	if _, err := gpu.OptimizerStep(p, g, v, cfg); err != nil {
		t.Fatal(err)
	}
	if p.Get(0) != 1<<31+999 || p.Get(1) != 1005 || p.BitWidth() != 33 {
		t.Fatalf("got %v at %d bits", p.ToInt64Slice(), p.BitWidth())
	}

	// The resident path cannot fall back, so it must report the overflow.
	q := NewDynamicBitTensor([]int{1}, 32)
	q.Set(0, 1<<31-1)
	pt, err := NewPersistentGpuTensor(hw, q)
	if err != nil {
		t.Fatal(err)
	}
	defer pt.Free()
	if err := pt.BufferGrad().WriteInt32([]int32{-1000}); err != nil {
		t.Fatal(err)
	}
	if _, err := gpu.OptimizerStepResident(pt.BufferInt64(), pt.BufferGrad(), pt.BufferVel(), pt.BufferPacked(), 1, 32, cfg); err == nil {
		t.Fatal("resident step wrapped past 32 bits without an error")
	}
}
