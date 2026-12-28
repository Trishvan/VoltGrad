package core

import (
	"fmt"
	"sync"
)

// PersistentGpuTensor maintains tensor parameters, gradients, and velocities persistently in GPU-accessible, host-coherent memory across training iterations.
//
// Memory Architecture & Preallocation Model:
// Each PersistentGpuTensor allocates 4 storage buffers in host-coherent GPU memory:
//  1. bufPacked: Packed dynamic bitstream words ([]uint32).
//  2. bufInt64:  64-bit uncompressed parameter values for high-precision MAC and auto-widening.
//  3. bufGrad:   Gradient accumulators (accumulated directly on GPU during backward passes).
//  4. bufVel:    First-moment velocity states for Momentum / Adam-Q optimizers.
//
// Each buffer is preallocated with capacity = len * 8 bytes (minimum 64 bytes). Across the 4 buffers,
// this preallocates approximately 32 bytes per parameter element (before Vulkan memory alignment).
// This preallocation provides fixed headroom for arbitrary Dynamic Bit Widening (DBW) up to 64 bits
// without triggering runtime reallocation, device stalls, or descriptor set rebinding during training.
// Note: While packed representation saves bandwidth, physical GPU buffer capacity does not shrink to 2-bit or 4-bit sizes.
//
// Memory Residency Scope:
// Buffers are allocated via CreateHostCoherentBuffer requesting VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT.
// On discrete GPUs with ReBAR, this resides in host-visible device local memory; on integrated GPUs or systems without ReBAR,
// it uses unified system memory directly addressable by the GPU compute queue.
// Model parameters, gradients, and momentum velocities remain resident across iterations;
// inputs and intermediate layer activations currently travel per-batch between Go slices and temporary GPU storage buffers.
type PersistentGpuTensor struct {
	hw        *HardwareContext
	tensor    *DynamicBitTensor
	bufPacked *GpuBuffer
	bufInt64  *GpuBuffer
	bufGrad   *GpuBuffer
	bufVel    *GpuBuffer
	isDirty   bool
	compact   bool // packed weights and momentum, no unpacked copy
	velBits   int  // momentum width of a compact tensor
	mu        sync.RWMutex
}

// NewPersistentGpuTensor creates a GPU-resident persistent tensor mirroring a DynamicBitTensor.
func NewPersistentGpuTensor(hw *HardwareContext, t *DynamicBitTensor) (*PersistentGpuTensor, error) {
	if hw == nil {
		return nil, fmt.Errorf("hardware context cannot be nil")
	}
	if t == nil {
		return nil, fmt.Errorf("tensor cannot be nil")
	}

	pt := &PersistentGpuTensor{
		hw:     hw,
		tensor: t,
	}

	if err := pt.Allocate(); err != nil {
		return nil, err
	}
	if err := pt.SyncToGPU(); err != nil {
		pt.Free()
		return nil, err
	}

	return pt, nil
}

// NewCompactGpuTensor keeps weights and momentum packed at their current widths and
// holds no unpacked copy, so a parameter takes k_w + k_v + 32 bits instead of 128.
// It needs the 32-bit execution path, whose gradient buffers are 32 bits wide.
func NewCompactGpuTensor(hw *HardwareContext, t *DynamicBitTensor) (*PersistentGpuTensor, error) {
	if hw == nil || t == nil {
		return nil, fmt.Errorf("hardware context and tensor cannot be nil")
	}
	if hw.Is64Bit() {
		return nil, fmt.Errorf("compact tensors need the 32-bit execution path (HardwareOptions.Force32Bit)")
	}
	if t.BitWidth() > 32 {
		return nil, fmt.Errorf("compact tensors hold at most 32 bits, got %d", t.BitWidth())
	}
	pt := &PersistentGpuTensor{hw: hw, tensor: t, compact: true, velBits: 2}
	for _, a := range []struct {
		buf  **GpuBuffer
		size uint64
	}{{&pt.bufPacked, packedBytes(t.Len(), t.BitWidth())}, {&pt.bufVel, packedBytes(t.Len(), 2)}, {&pt.bufGrad, packedBytes(t.Len(), 32)}} {
		b, err := hw.CreateHostCoherentBuffer(a.size)
		if err != nil {
			pt.Free()
			return nil, fmt.Errorf("failed allocating compact tensor: %w", err)
		}
		b.Clear()
		*a.buf = b
	}
	if err := pt.bufPacked.WriteUint32(t.Words()); err != nil {
		pt.Free()
		return nil, err
	}
	return pt, nil
}

// packedBytes is the size of n packed k-bit values in whole 32-bit words.
func packedBytes(n, k int) uint64 { return uint64(max((n*k+31)/32, 1)) * 4 }

// IsCompact reports whether the tensor uses the compact layout.
func (pt *PersistentGpuTensor) IsCompact() bool { return pt.compact }

// DeviceBytes returns the memory that the tensor's GPU buffers occupy.
func (pt *PersistentGpuTensor) DeviceBytes() uint64 {
	pt.mu.RLock()
	defer pt.mu.RUnlock()
	var s uint64
	for _, b := range []*GpuBuffer{pt.bufPacked, pt.bufInt64, pt.bufGrad, pt.bufVel} {
		if b != nil {
			s += b.Capacity()
		}
	}
	return s
}

// Allocate provisions the persistent host-coherent storage buffers on the GPU device.
func (pt *PersistentGpuTensor) Allocate() error {
	pt.mu.Lock()
	defer pt.mu.Unlock()

	// In 64-bit mode (shaderInt64), preallocates capacity = len * 8 bytes (approx 32 bytes/elem across 4 buffers).
	// In 32-bit mode (pure GLSL 4.50), preallocates capacity = len * 4 bytes (approx 16 bytes/elem across 4 buffers, saving 50% VRAM).
	elemBytes := uint64(8)
	if !pt.hw.Is64Bit() {
		elemBytes = 4
	}
	neededBytes := uint64(pt.tensor.Len()) * elemBytes
	if neededBytes < 64 {
		neededBytes = 64
	}

	var err error
	pt.bufPacked, err = pt.hw.CreateHostCoherentBuffer(neededBytes)
	if err != nil {
		return fmt.Errorf("failed allocating persistent packed buffer: %w", err)
	}

	pt.bufInt64, err = pt.hw.CreateHostCoherentBuffer(neededBytes)
	if err != nil {
		pt.bufPacked.Free()
		pt.bufPacked = nil
		return fmt.Errorf("failed allocating persistent int64 buffer: %w", err)
	}

	pt.bufGrad, err = pt.hw.CreateHostCoherentBuffer(neededBytes)
	if err != nil {
		pt.bufPacked.Free()
		pt.bufInt64.Free()
		pt.bufPacked = nil
		pt.bufInt64 = nil
		return fmt.Errorf("failed allocating persistent grad buffer: %w", err)
	}

	pt.bufVel, err = pt.hw.CreateHostCoherentBuffer(neededBytes)
	if err != nil {
		pt.bufPacked.Free()
		pt.bufInt64.Free()
		pt.bufGrad.Free()
		pt.bufPacked = nil
		pt.bufInt64 = nil
		pt.bufGrad = nil
		return fmt.Errorf("failed allocating persistent vel buffer: %w", err)
	}

	// Zero-initialize buffers
	pt.bufPacked.Clear()
	pt.bufInt64.Clear()
	pt.bufGrad.Clear()
	pt.bufVel.Clear()

	return nil
}

// SyncToGPU writes the CPU tensor's current data into the resident GPU buffers.
func (pt *PersistentGpuTensor) SyncToGPU() error {
	pt.mu.Lock()
	defer pt.mu.Unlock()

	if pt.bufPacked == nil || pt.bufInt64 == nil {
		return fmt.Errorf("persistent GPU buffers are not allocated")
	}

	words := pt.tensor.Words()
	if err := pt.bufPacked.SetActiveSize(uint64(len(words) * 4)); err != nil {
		return fmt.Errorf("failed to set active size on packed buffer: %w", err)
	}
	if err := pt.bufPacked.WriteUint32(words); err != nil {
		return fmt.Errorf("failed to sync packed words to GPU: %w", err)
	}

	if pt.hw.Is64Bit() {
		int64s := pt.tensor.ToInt64Slice()
		if err := pt.bufInt64.SetActiveSize(uint64(len(int64s) * 8)); err != nil {
			return fmt.Errorf("failed to set active size on int64 buffer: %w", err)
		}
		if err := pt.bufInt64.WriteInt64(int64s); err != nil {
			return fmt.Errorf("failed to sync int64 elements to GPU: %w", err)
		}
	} else {
		int32s := pt.tensor.ToInt32Slice()
		if err := pt.bufInt64.SetActiveSize(uint64(len(int32s) * 4)); err != nil {
			return fmt.Errorf("failed to set active size on int32 buffer: %w", err)
		}
		if err := pt.bufInt64.WriteInt32(int32s); err != nil {
			return fmt.Errorf("failed to sync int32 elements to GPU: %w", err)
		}
	}

	pt.isDirty = false
	return nil
}

// SyncToHost reads back the GPU buffer's contents into the CPU DynamicBitTensor.
func (pt *PersistentGpuTensor) SyncToHost() error {
	pt.mu.Lock()
	defer pt.mu.Unlock()

	if pt.compact {
		n := (pt.tensor.Len()*pt.tensor.BitWidth() + 31) / 32
		words, err := pt.bufPacked.ReadUint32(n)
		if err != nil {
			return fmt.Errorf("failed to read back compact GPU tensor: %w", err)
		}
		pt.tensor.SetWords(words, pt.tensor.BitWidth())
		pt.isDirty = false
		return nil
	}
	if pt.bufInt64 == nil {
		return fmt.Errorf("persistent GPU buffer is not allocated")
	}

	numElements := pt.tensor.Len()
	if pt.hw.Is64Bit() {
		int64s, err := pt.bufInt64.ReadInt64(numElements)
		if err != nil {
			return fmt.Errorf("failed to read back persistent GPU int64 buffer: %w", err)
		}
		pt.tensor.FromInt64Slice(int64s)
	} else {
		int32s, err := pt.bufInt64.ReadInt32(numElements)
		if err != nil {
			return fmt.Errorf("failed to read back persistent GPU int32 buffer: %w", err)
		}
		pt.tensor.FromInt32Slice(int32s)
	}

	if pt.bufPacked != nil {
		numWords := len(pt.tensor.Words())
		if words, err := pt.bufPacked.ReadUint32(numWords); err == nil {
			pt.tensor.SetWords(words, pt.tensor.BitWidth())
		}
	}

	pt.isDirty = false
	return nil
}

// Buffer returns the primary packed GPU buffer for compute kernel execution.
func (pt *PersistentGpuTensor) Buffer() *GpuBuffer {
	pt.mu.RLock()
	defer pt.mu.RUnlock()
	return pt.bufPacked
}

// BufferPacked returns the packed DBW words GPU buffer.
func (pt *PersistentGpuTensor) BufferPacked() *GpuBuffer {
	pt.mu.RLock()
	defer pt.mu.RUnlock()
	return pt.bufPacked
}

// Is64Bit reports whether this persistent tensor is provisioned for 64-bit or 32-bit execution.
func (pt *PersistentGpuTensor) Is64Bit() bool {
	return pt.hw.Is64Bit()
}

// BufferParam returns the uncompressed parameter GPU buffer (int64 in 64-bit mode, int32 in 32-bit mode).
func (pt *PersistentGpuTensor) BufferParam() *GpuBuffer {
	pt.mu.RLock()
	defer pt.mu.RUnlock()
	return pt.bufInt64
}

// BufferInt64 returns the uncompressed parameter GPU buffer used by the optimizer (BufferParam alias).
func (pt *PersistentGpuTensor) BufferInt64() *GpuBuffer {
	pt.mu.RLock()
	defer pt.mu.RUnlock()
	return pt.bufInt64
}

// BufferGrad returns the 64-bit gradient accumulation GPU buffer.
func (pt *PersistentGpuTensor) BufferGrad() *GpuBuffer {
	pt.mu.RLock()
	defer pt.mu.RUnlock()
	return pt.bufGrad
}

// BufferVel returns the 64-bit optimizer velocity GPU buffer.
func (pt *PersistentGpuTensor) BufferVel() *GpuBuffer {
	pt.mu.RLock()
	defer pt.mu.RUnlock()
	return pt.bufVel
}

// IsAllocated reports whether the GPU buffers are allocated and ready.
func (pt *PersistentGpuTensor) IsAllocated() bool {
	pt.mu.RLock()
	defer pt.mu.RUnlock()
	return pt.bufPacked != nil && (pt.compact || pt.bufInt64 != nil)
}

// ClearGrad zeroes out the resident GPU gradient buffer.
func (pt *PersistentGpuTensor) ClearGrad() {
	pt.mu.Lock()
	defer pt.mu.Unlock()
	if pt.bufGrad != nil {
		pt.bufGrad.Clear()
	}
}

// Tensor returns the underlying DynamicBitTensor.
func (pt *PersistentGpuTensor) Tensor() *DynamicBitTensor {
	return pt.tensor
}

// MarkDirty marks that the GPU buffer has been mutated by an in-place GPU kernel.
func (pt *PersistentGpuTensor) MarkDirty() {
	pt.mu.Lock()
	pt.isDirty = true
	pt.mu.Unlock()
}

// IsDirty returns true if the GPU buffer has updates not yet synchronized to CPU.
func (pt *PersistentGpuTensor) IsDirty() bool {
	pt.mu.RLock()
	defer pt.mu.RUnlock()
	return pt.isDirty
}

// Free releases all persistent GPU buffers.
func (pt *PersistentGpuTensor) Free() {
	pt.mu.Lock()
	defer pt.mu.Unlock()
	if pt.bufPacked != nil {
		pt.bufPacked.Free()
		pt.bufPacked = nil
	}
	if pt.bufInt64 != nil {
		pt.bufInt64.Free()
		pt.bufInt64 = nil
	}
	if pt.bufGrad != nil {
		pt.bufGrad.Free()
		pt.bufGrad = nil
	}
	if pt.bufVel != nil {
		pt.bufVel.Free()
		pt.bufVel = nil
	}
}
