package core

import (
	"fmt"
	"math"
)

// OptimizerType designates the parameter update strategy.
type OptimizerType int

const (
	OptimizerSGD OptimizerType = iota
	OptimizerSGDMomentum
	OptimizerAdamQ
)

// RoundingMode selects how the optimizer drops fractional bits.
type RoundingMode int

const (
	// RoundFloor is an arithmetic right shift. It rounds towards minus infinity, so
	// every shift carries a bias of about -0.5 LSB, and a momentum buffer that has
	// once been negative never decays to zero.
	RoundFloor RoundingMode = iota
	// RoundNearest adds half an LSB before the shift, which removes the bias.
	RoundNearest
)

func (m RoundingMode) shift(v int64, s uint) int64 {
	if m == RoundNearest && s > 0 {
		v += int64(1) << (s - 1)
	}
	return v >> s
}

// OptimizerConfig configures parameter optimization.
type OptimizerConfig struct {
	Type            OptimizerType
	LearningRateQ16 int32        // Learning rate in Q16 (e.g. 0.01 * 65536 = 655)
	MomentumBeta    int32        // Momentum factor in Q16 (e.g. 0.9 * 65536 = 58982)
	WeightDecayQ16  int32        // L2 regularizer in Q16 (optional)
	FractionalBits  uint         // Fixed-point scaling (usually 16 for Q16)
	Rounding        RoundingMode // How shifts round; the zero value keeps the original floor behaviour
}

// DefaultOptimizerConfig returns recommended default hyperparameters.
func DefaultOptimizerConfig() OptimizerConfig {
	return OptimizerConfig{
		Type:            OptimizerSGDMomentum,
		LearningRateQ16: 655,   // ~0.01
		MomentumBeta:    58982, // 0.9
		WeightDecayQ16:  0,
		FractionalBits:  Q16FractionalBits,
	}
}

// DynamicBitOptimizer manages fixed-point integer parameter updates with mandatory Dynamic Bit Widening.
//
// Update Rule:
//
//	w_{i,j}(t+1) = w_{i,j}(t) - \lfloor \eta \cdot g_{i,j}(t) / 2^{Q_f} \rfloor
//
// If the updated weight w(t+1) exceeds the tensor's current bit-width, the DynamicBitTensor
// automatically triggers DBW expansion without precision loss.
type DynamicBitOptimizer struct {
	config     OptimizerConfig
	velocities [][]*DynamicBitTensor // Momentum velocity per parameter tensor
	steps      int64
}

// NewDynamicBitOptimizer constructs an optimizer for the target model architecture.
func NewDynamicBitOptimizer(config OptimizerConfig, model ModelArchitecture) *DynamicBitOptimizer {
	params := model.Parameters()
	velocities := make([][]*DynamicBitTensor, 1)
	velocities[0] = make([]*DynamicBitTensor, len(params))

	for i, p := range params {
		// Initialize velocity buffer with same shape, starting at minimal 2-bit
		velocities[0][i] = NewDynamicBitTensor(p.Shape(), 2)
	}

	return &DynamicBitOptimizer{
		config:     config,
		velocities: velocities,
		steps:      0,
	}
}

// NewDynamicBitOptimizerWithVelocities constructs an optimizer with explicit velocity tensors.
func NewDynamicBitOptimizerWithVelocities(config OptimizerConfig, velocities [][]*DynamicBitTensor) *DynamicBitOptimizer {
	return &DynamicBitOptimizer{
		config:     config,
		velocities: velocities,
		steps:      0,
	}
}

// Step performs one optimization step over all model parameters and gradients.
// Returns a summary of any DBW bit widening that occurred during the update.
func (opt *DynamicBitOptimizer) Step(model ModelArchitecture) ([]string, error) {
	params := model.Parameters()
	grads := model.Gradients()

	if len(params) != len(grads) {
		return nil, fmt.Errorf("param count %d != grad count %d", len(params), len(grads))
	}

	opt.steps++
	var wideningNotices []string

	for pIdx := 0; pIdx < len(params); pIdx++ {
		p := params[pIdx]
		g := grads[pIdx]
		v := opt.velocities[0][pIdx]

		if p.Len() != g.Len() {
			return nil, fmt.Errorf("param tensor %d len %d != grad len %d", pIdx, p.Len(), g.Len())
		}

		if notice := opt.StepParamCPU(pIdx, p, g, v); notice != "" {
			wideningNotices = append(wideningNotices, notice)
		}
	}

	return wideningNotices, nil
}

// StepParamCPU executes a single parameter tensor update on the CPU reference engine.
func (opt *DynamicBitOptimizer) StepParamCPU(pIdx int, p, g, v *DynamicBitTensor) string {
	lr := int64(opt.config.LearningRateQ16)
	beta := int64(opt.config.MomentumBeta)
	one := int64(1 << opt.config.FractionalBits)
	shift := opt.config.FractionalBits
	rnd := opt.config.Rounding
	oldBits := p.BitWidth()

	// Work in blocks, so unpacked values never take more than a few kilobytes.
	const block = 512
	var bw, bg, bv [block]int64
	useV := opt.config.Type != OptimizerSGD
	for s := 0; s < p.Len(); s += block {
		n := min(block, p.Len()-s)
		w, gr, vel := bw[:n], bg[:n], bv[:n]
		p.UnpackRange(w, s)
		g.UnpackRange(gr, s)
		if useV {
			v.UnpackRange(vel, s)
		}
		for i := range w {
			gradVal := gr[i]
			currW := w[i]

			var updateStep int64

			switch opt.config.Type {
			case OptimizerSGD:
				updateStep = rnd.shift(lr*gradVal, shift)

			case OptimizerSGDMomentum:
				oldV := vel[i]
				newV := rnd.shift(beta*oldV+(one-beta)*gradVal, shift)
				vel[i] = newV
				updateStep = rnd.shift(lr*newV, shift)

			case OptimizerAdamQ:
				oldV := vel[i]
				newV := rnd.shift(beta*oldV+(one-beta)*gradVal, shift)
				vel[i] = newV
				sign := int64(0)
				if newV > 0 {
					sign = 1
				} else if newV < 0 {
					sign = -1
				}
				updateStep = (lr * sign) >> 1
			}

			if opt.config.WeightDecayQ16 > 0 {
				decay := rnd.shift(int64(opt.config.WeightDecayQ16)*currW, shift)
				currW -= decay
			}

			newW := currW - updateStep
			w[i] = newW
		}
		p.PackRange(w, s)
		if useV {
			v.PackRange(vel, s)
		}
	}

	newBits := p.BitWidth()
	if newBits > oldBits {
		return fmt.Sprintf("Param[%d]: DBW extended %d bits -> %d bits (Zero Clipping)", pIdx, oldBits, newBits)
	}
	return ""
}

// StepCtx performs an optimization step using GPU acceleration if available in ctx, or falls back to CPU.
func (opt *DynamicBitOptimizer) StepCtx(ctx *ComputeContext, model ModelArchitecture) ([]string, error) {
	if ctx != nil && ctx.IsGPU() {
		return opt.StepGPU(ctx.GpuEngine(), model)
	}
	return opt.Step(model)
}

// StepGPU executes parameter optimization directly on the physical GPU, including DBW expansion tracking.
func (opt *DynamicBitOptimizer) StepGPU(gpu *GpuEngine, model ModelArchitecture) ([]string, error) {
	params := model.Parameters()
	grads := model.Gradients()

	if len(params) != len(grads) {
		return nil, fmt.Errorf("param count %d != grad count %d", len(params), len(grads))
	}

	opt.steps++
	var wideningNotices []string

	for pIdx := 0; pIdx < len(params); pIdx++ {
		p := params[pIdx]
		g := grads[pIdx]
		v := opt.velocities[0][pIdx]

		// Dynamic precision check: if tensor bit-width exceeds 32 bits on a 32-bit GPU device,
		// gracefully route the parameter update through the exact 64-bit CPU reference implementation.
		if !gpu.HardwareContext().Is64Bit() && p.BitWidth() > 32 {
			if pt := p.PersistentGPU(); pt != nil && pt.IsAllocated() {
				_ = pt.SyncToHost()
			}
			if notice := opt.StepParamCPU(pIdx, p, g, v); notice != "" {
				wideningNotices = append(wideningNotices, notice)
			}
			continue
		}

		if pt := p.PersistentGPU(); pt != nil && pt.IsAllocated() {
			oldBits := p.BitWidth()
			var newBits int
			var err error
			if pt.IsCompact() {
				newBits, err = gpu.OptimizerStepCompact(pt, opt.config)
			} else {
				newBits, err = gpu.OptimizerStepResident(
					pt.BufferInt64(), pt.BufferGrad(), pt.BufferVel(), pt.BufferPacked(),
					p.Len(), oldBits, opt.config)
			}
			if err != nil {
				return nil, fmt.Errorf("resident GPU optimizer step failed on param %d: %w", pIdx, err)
			}
			p.SetBitWidth(newBits)
			if newBits > oldBits {
				wideningNotices = append(wideningNotices, fmt.Sprintf("Param[%d]: DBW extended %d bits -> %d bits on GPU (Zero Clipping)", pIdx, oldBits, newBits))
			}
			continue
		}

		oldBits := p.BitWidth()
		newBits, err := gpu.OptimizerStep(p, g, v, opt.config)
		if err != nil {
			return nil, fmt.Errorf("GPU optimizer step failed on param %d: %w", pIdx, err)
		}

		if newBits > oldBits {
			wideningNotices = append(wideningNotices, fmt.Sprintf("Param[%d]: DBW extended %d bits -> %d bits on GPU (Zero Clipping)", pIdx, oldBits, newBits))
		}
	}

	return wideningNotices, nil
}

// LearningRateCosineDecay computes updated Q16 learning rate following a cosine schedule.
func LearningRateCosineDecay(baseLRQ16 int32, epoch, maxEpochs int) int32 {
	if epoch >= maxEpochs {
		epoch = maxEpochs - 1
	}
	cosVal := math.Cos(math.Pi * float64(epoch) / float64(maxEpochs))
	factor := 0.5 * (1.0 + cosVal)
	decayed := float64(baseLRQ16) * (0.05 + 0.95*factor)
	return int32(decayed)
}
