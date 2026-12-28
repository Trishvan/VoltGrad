package core

import (
	"fmt"
	"math"
)

// LinearLayer provides a standard parameterized fully-connected layer with weights and optional bias.
type LinearLayer struct {
	Name      string
	InDim     int
	OutDim    int
	Weight    *DynamicBitTensor // Shape: [OutDim, InDim]
	GradW     *DynamicBitTensor
	Bias      *DynamicBitTensor // Shape: [OutDim]
	GradBias  *DynamicBitTensor
	UseBias   bool
	GpuWeight *PersistentGpuTensor
	GpuBias   *PersistentGpuTensor
}

// NewLinearLayer creates a linear layer starting with initialBits (e.g. 2 bits).
func NewLinearLayer(name string, inDim, outDim int, initialBits int, useBias bool) *LinearLayer {
	if initialBits < 2 {
		initialBits = 2
	}

	l := &LinearLayer{
		Name:    name,
		InDim:   inDim,
		OutDim:  outDim,
		Weight:  NewDynamicBitTensor([]int{outDim, inDim}, initialBits),
		GradW:   NewDynamicBitTensor([]int{outDim, inDim}, initialBits),
		UseBias: useBias,
	}

	if useBias {
		l.Bias = NewDynamicBitTensor([]int{outDim}, initialBits)
		l.GradBias = NewDynamicBitTensor([]int{outDim}, initialBits)
	}

	return l
}

// Forward computes output = (W * x) >> shift + bias.
func (l *LinearLayer) Forward(x []int32, shift uint) ([]int32, error) {
	var bias *DynamicBitTensor
	if l.UseBias {
		bias = l.Bias
	}
	return MatMulVecWithBias64(l.Weight, x, bias, shift)
}

// ForwardCtx computes output using physical GPU acceleration when available, with automatic CPU fallback.
func (l *LinearLayer) ForwardCtx(ctx *ComputeContext, x []int32, shift uint) ([]int32, error) {
	if ctx != nil && ctx.IsGPU() {
		// Dynamic precision check: if weight bit-width exceeds 32 bits on a 32-bit GPU device,
		// gracefully route through the exact 64-bit CPU reference implementation.
		if !ctx.GpuEngine().HardwareContext().Is64Bit() && l.Weight.BitWidth() > 32 {
			if l.GpuWeight != nil && l.GpuWeight.IsDirty() {
				_ = l.GpuWeight.SyncToHost()
			}
			if l.GpuBias != nil && l.GpuBias.IsDirty() {
				_ = l.GpuBias.SyncToHost()
			}
			return l.Forward(x, shift)
		}
		if l.GpuWeight != nil && l.GpuWeight.IsAllocated() {
			var biasBuf *GpuBuffer
			if l.UseBias && l.GpuBias != nil {
				biasBuf = l.GpuBias.BufferInt64()
			}
			return ctx.GpuEngine().MatMulForwardResident(
				l.GpuWeight.BufferPacked(), biasBuf, x, l.OutDim, l.InDim, l.Weight.BitWidth(), shift)
		}
		return ctx.GpuEngine().MatMulForward(l.Weight, x, l.Bias, shift)
	}
	return l.Forward(x, shift)
}

// ForwardBatched computes output for a batch: Y[B, OutDim] = (X[B, InDim] * W^T) >> shift + bias.
// Each weight row is unpacked once and reused for the whole batch, so the cost of packed
// storage is divided by the batch size and the scratch space is a single row.
func (l *LinearLayer) ForwardBatched(x []int32, batchSize int, shift uint) ([]int32, error) {
	if len(x) < batchSize*l.InDim {
		return nil, fmt.Errorf("input length %d < batchSize*inDim %d", len(x), batchSize*l.InDim)
	}
	out := make([]int32, batchSize*l.OutDim)
	row := make([]int64, l.InDim)
	for r := 0; r < l.OutDim; r++ {
		l.Weight.UnpackRange(row, r*l.InDim)
		var bias int64
		if l.UseBias {
			bias = l.Bias.Get(r)
		}
		for b := 0; b < batchSize; b++ {
			var s int64
			for c, v := range x[b*l.InDim : (b+1)*l.InDim] {
				s += row[c] * int64(v)
			}
			out[b*l.OutDim+r] = clampInt32(s>>shift + bias)
		}
	}
	return out, nil
}

// ForwardBatchedCtx computes batched output using GPU acceleration when available, with automatic CPU fallback.
func (l *LinearLayer) ForwardBatchedCtx(ctx *ComputeContext, x []int32, batchSize int, shift uint) ([]int32, error) {
	if ctx != nil && ctx.IsGPU() {
		if !ctx.GpuEngine().HardwareContext().Is64Bit() && l.Weight.BitWidth() > 32 {
			if l.GpuWeight != nil && l.GpuWeight.IsDirty() {
				_ = l.GpuWeight.SyncToHost()
			}
			if l.GpuBias != nil && l.GpuBias.IsDirty() {
				_ = l.GpuBias.SyncToHost()
			}
			return l.ForwardBatched(x, batchSize, shift)
		}
		if l.GpuWeight != nil && l.GpuWeight.IsAllocated() {
			var biasBuf *GpuBuffer
			if l.UseBias && l.GpuBias != nil {
				biasBuf = l.GpuBias.BufferInt64()
			}
			return ctx.GpuEngine().MatMulBatchedForwardResident(
				l.GpuWeight.BufferPacked(), biasBuf, x, batchSize, l.OutDim, l.InDim, l.Weight.BitWidth(), shift)
		}
		var bias *DynamicBitTensor
		if l.UseBias {
			bias = l.Bias
		}
		return ctx.GpuEngine().MatMulBatchedForward(l.Weight, x, batchSize, bias, shift)
	}
	return l.ForwardBatched(x, batchSize, shift)
}

// Backward calculates gradients dW and dX.
func (l *LinearLayer) Backward(dOut []int32, x []int32, shift uint) ([]int32, error) {
	if l.UseBias {
		for i := 0; i < l.OutDim; i++ {
			l.GradBias.Add(i, int64(dOut[i]))
		}
	}
	return MatMulVecBackward(dOut, x, l.Weight, l.GradW, shift)
}

// BackwardCtx calculates gradients using physical GPU acceleration when available, with automatic CPU fallback.
func (l *LinearLayer) BackwardCtx(ctx *ComputeContext, dOut []int32, x []int32, shift uint) ([]int32, error) {
	if ctx != nil && ctx.IsGPU() {
		if !ctx.GpuEngine().HardwareContext().Is64Bit() && l.Weight.BitWidth() > 32 {
			if l.GpuWeight != nil && l.GpuWeight.IsDirty() {
				_ = l.GpuWeight.SyncToHost()
			}
			if l.GpuBias != nil && l.GpuBias.IsDirty() {
				_ = l.GpuBias.SyncToHost()
			}
			return l.Backward(dOut, x, shift)
		}
		if l.GpuWeight != nil && l.GpuWeight.IsAllocated() {
			var gradBiasBuf *GpuBuffer
			if l.UseBias && l.GpuBias != nil {
				gradBiasBuf = l.GpuBias.BufferGrad()
			}
			return ctx.GpuEngine().MatMulBackwardResident(
				dOut, x, l.OutDim, l.InDim, l.Weight.BitWidth(), shift,
				l.GpuWeight.BufferPacked(), l.GpuWeight.BufferGrad(), gradBiasBuf)
		}
		return ctx.GpuEngine().MatMulBackward(dOut, x, l.Weight, l.GradW, l.GradBias, shift)
	}
	return l.Backward(dOut, x, shift)
}

// BackwardBatched calculates gradients across an entire batch on the CPU. Like
// ForwardBatched, it unpacks each weight and gradient row once per batch.
func (l *LinearLayer) BackwardBatched(dOut []int32, x []int32, batchSize int, shift uint) ([]int32, error) {
	if len(dOut) < batchSize*l.OutDim || len(x) < batchSize*l.InDim {
		return nil, fmt.Errorf("batch of %d needs %d and %d values, got %d and %d",
			batchSize, batchSize*l.OutDim, batchSize*l.InDim, len(dOut), len(x))
	}
	acc := make([]int64, batchSize*l.InDim)
	row, grad := make([]int64, l.InDim), make([]int64, l.InDim)
	for r := 0; r < l.OutDim; r++ {
		l.Weight.UnpackRange(row, r*l.InDim)
		l.GradW.UnpackRange(grad, r*l.InDim)
		var bias int64
		for b := 0; b < batchSize; b++ {
			d := int64(dOut[b*l.OutDim+r])
			if d == 0 {
				continue
			}
			bias += d
			a := acc[b*l.InDim : (b+1)*l.InDim]
			for c, v := range x[b*l.InDim : (b+1)*l.InDim] {
				a[c] += d * row[c]
				grad[c] += (d * int64(v)) >> shift
			}
		}
		l.GradW.PackRange(grad, r*l.InDim)
		if l.UseBias {
			l.GradBias.Add(r, bias)
		}
	}
	dX := make([]int32, len(acc))
	for i, v := range acc {
		dX[i] = clampInt32(v >> shift)
	}
	return dX, nil
}

func clampInt32(v int64) int32 {
	return int32(min(max(v, math.MinInt32), math.MaxInt32))
}

// BackwardBatchedCtx calculates gradients using physical GPU batched acceleration when available.
func (l *LinearLayer) BackwardBatchedCtx(ctx *ComputeContext, dOut []int32, x []int32, batchSize int, shift uint) ([]int32, error) {
	if ctx != nil && ctx.IsGPU() {
		if !ctx.GpuEngine().HardwareContext().Is64Bit() && l.Weight.BitWidth() > 32 {
			if l.GpuWeight != nil && l.GpuWeight.IsDirty() {
				_ = l.GpuWeight.SyncToHost()
			}
			if l.GpuBias != nil && l.GpuBias.IsDirty() {
				_ = l.GpuBias.SyncToHost()
			}
			return l.BackwardBatched(dOut, x, batchSize, shift)
		}
		if l.GpuWeight != nil && l.GpuWeight.IsAllocated() {
			var gradBiasBuf *GpuBuffer
			if l.UseBias && l.GpuBias != nil {
				gradBiasBuf = l.GpuBias.BufferGrad()
			}
			return ctx.GpuEngine().MatMulBatchedBackwardResident(
				dOut, x, batchSize, l.OutDim, l.InDim, l.Weight.BitWidth(), shift,
				l.GpuWeight.BufferPacked(), l.GpuWeight.BufferGrad(), gradBiasBuf)
		}
		var gradBias *DynamicBitTensor
		if l.UseBias {
			gradBias = l.GradBias
		}
		return ctx.GpuEngine().MatMulBatchedBackward(dOut, x, batchSize, l.Weight, l.GradW, gradBias, shift)
	}
	return l.BackwardBatched(dOut, x, batchSize, shift)
}

// ZeroGrad zeroes out gradient tensors.
func (l *LinearLayer) ZeroGrad() {
	for i := 0; i < l.GradW.Len(); i++ {
		l.GradW.Set(i, 0)
	}
	if l.GpuWeight != nil {
		l.GpuWeight.ClearGrad()
	}
	if l.UseBias {
		for i := 0; i < l.GradBias.Len(); i++ {
			l.GradBias.Set(i, 0)
		}
		if l.GpuBias != nil {
			l.GpuBias.ClearGrad()
		}
	}
}

// InitWeightsIdentity initializes diagonal elements to 1.0 (Q16) and others to 0.
func (l *LinearLayer) InitWeightsIdentity(scale int32) {
	for r := 0; r < l.OutDim; r++ {
		for c := 0; c < l.InDim; c++ {
			idx := r*l.InDim + c
			if r == c {
				l.Weight.SetInt32(idx, scale)
			} else {
				l.Weight.SetInt32(idx, 0)
			}
		}
	}
}

// BindGPU allocates and binds persistent GPU buffers for the layer's weights and biases.
func (l *LinearLayer) BindGPU(hw *HardwareContext) error {
	return l.bindGPU(hw, NewPersistentGpuTensor)
}

// BindGPUCompact is BindGPU with weights and momentum packed on the device. Biases keep
// the standard layout, because the forward kernels read them unpacked.
func (l *LinearLayer) BindGPUCompact(hw *HardwareContext) error {
	return l.bindGPU(hw, NewCompactGpuTensor)
}

func (l *LinearLayer) bindGPU(hw *HardwareContext, alloc func(*HardwareContext, *DynamicBitTensor) (*PersistentGpuTensor, error)) error {
	pw, err := alloc(hw, l.Weight)
	if err != nil {
		return err
	}
	l.GpuWeight = pw
	l.Weight.SetPersistentGPU(pw)

	if l.UseBias && l.Bias != nil {
		pb, err := NewPersistentGpuTensor(hw, l.Bias)
		if err != nil {
			pw.Free()
			l.GpuWeight = nil
			l.Weight.SetPersistentGPU(nil)
			return err
		}
		l.GpuBias = pb
		l.Bias.SetPersistentGPU(pb)
	}
	return nil
}

// SyncToHost synchronizes resident GPU weights and biases back into CPU memory.
func (l *LinearLayer) SyncToHost() error {
	if l.GpuWeight != nil {
		if err := l.GpuWeight.SyncToHost(); err != nil {
			return err
		}
	}
	if l.GpuBias != nil {
		if err := l.GpuBias.SyncToHost(); err != nil {
			return err
		}
	}
	return nil
}

// FreeGPU releases all persistent GPU tensor allocations for this layer.
func (l *LinearLayer) FreeGPU() {
	if l.GpuWeight != nil {
		l.GpuWeight.Free()
		l.GpuWeight = nil
		l.Weight.SetPersistentGPU(nil)
	}
	if l.GpuBias != nil {
		l.GpuBias.Free()
		l.GpuBias = nil
		if l.Bias != nil {
			l.Bias.SetPersistentGPU(nil)
		}
	}
}
