package core

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/bits"
)

// DynamicBitTensor represents an arbitrary bit-width signed integer tensor with Dynamic Bit Widening (DBW).
// It stores weights, gradients, or activations packed into compact bitstreams.
//
// Whenever any parameter update or gradient accumulation exceeds the current bit-width representation
// limit [-2^(W-1), 2^(W-1)-1], the tensor automatically and dynamically widens its bit allocation
// (e.g., 2-bit -> 3-bit -> ... -> 16-bit -> 32-bit -> 64-bit) and re-packs the underlying raw bitstream
// with zero clipping and zero quantization noise.
type DynamicBitTensor struct {
	shape       []int
	length      int
	bitWidth    int
	data        []byte
	gpuResident *PersistentGpuTensor
}

// NewDynamicBitTensor creates a new dynamic bit tensor with the specified shape and initial bit width (2..64).
func NewDynamicBitTensor(shape []int, initialBits int) *DynamicBitTensor {
	if initialBits < 2 {
		initialBits = 2
	}
	if initialBits > 64 {
		initialBits = 64
	}

	totalLen := 1
	for _, dim := range shape {
		if dim <= 0 {
			totalLen = 0
			break
		}
		totalLen *= dim
	}
	if len(shape) == 0 {
		totalLen = 0
	}

	totalBits := totalLen * initialBits
	totalBytes := (totalBits + 7) / 8

	return &DynamicBitTensor{
		shape:    append([]int{}, shape...),
		length:   totalLen,
		bitWidth: initialBits,
		data:     make([]byte, totalBytes),
	}
}

// Shape returns the tensor dimensions.
func (t *DynamicBitTensor) Shape() []int {
	return append([]int{}, t.shape...)
}

// Len returns the total number of scalar elements.
func (t *DynamicBitTensor) Len() int {
	return t.length
}

// BitWidth returns the active bits per element.
func (t *DynamicBitTensor) BitWidth() int {
	return t.bitWidth
}

// SetBitWidth manually widens the active bit width within (bitWidth, 64], dynamically widening if necessary.
// In accordance with ADR-0001, narrowing is strictly rejected to prevent bitstream decoding corruption.
func (t *DynamicBitTensor) SetBitWidth(w int) {
	if w <= t.bitWidth || w > 64 {
		return
	}
	t.Widen(w)
}

// SetPersistentGPU binds a persistent GPU tensor instance to this DynamicBitTensor.
func (t *DynamicBitTensor) SetPersistentGPU(pt *PersistentGpuTensor) {
	t.gpuResident = pt
}

// PersistentGPU returns the persistent GPU tensor instance if bound, or nil.
func (t *DynamicBitTensor) PersistentGPU() *PersistentGpuTensor {
	return t.gpuResident
}

// MemoryBytes returns the actual physical bytes consumed by the packed bitstream.
func (t *DynamicBitTensor) MemoryBytes() int {
	return len(t.data)
}

// UncompressedInt32Bytes returns the memory bytes that standard 32-bit integers would require.
func (t *DynamicBitTensor) UncompressedInt32Bytes() int {
	return t.length * 4
}

// CompressionRatio returns the memory savings ratio over 32-bit storage.
func (t *DynamicBitTensor) CompressionRatio() float64 {
	if len(t.data) == 0 {
		return 1.0
	}
	return float64(t.UncompressedInt32Bytes()) / float64(len(t.data))
}

// BitsNeeded64 calculates the minimum bit width (2..64) required to represent signed integer v.
func BitsNeeded64(v int64) int {
	for w := 2; w < 64; w++ {
		minVal, maxVal := MinMax64(w)
		if v >= minVal && v <= maxVal {
			return w
		}
	}
	return 64
}

// BitsNeeded32 calculates the minimum bit width required to represent signed 32-bit integer v.
func BitsNeeded32(v int32) int {
	return BitsNeeded64(int64(v))
}

// MinMax64 returns the representable [min, max] range for signed integers of bit width W (2..64).
func MinMax64(width int) (minVal, maxVal int64) {
	if width <= 1 {
		return 0, 0
	}
	if width >= 64 {
		return math.MinInt64, math.MaxInt64
	}
	half := int64(1) << (width - 1)
	return -half, half - 1
}

// Get reads the signed integer at linear index i as int64.
func (t *DynamicBitTensor) Get(i int) int64 {
	if i < 0 || i >= t.length {
		panic(fmt.Sprintf("DynamicBitTensor index %d out of bounds [0, %d)", i, t.length))
	}

	return signExtend(loadBits(t.data, i*t.bitWidth, t.bitWidth), t.bitWidth)
}

// GetInt32 returns the signed 32-bit integer at linear index i.
func (t *DynamicBitTensor) GetInt32(i int) int32 {
	return int32(t.Get(i))
}

// Set writes signed integer v at linear index i, dynamically widening the tensor bit-depth if v overflows.
func (t *DynamicBitTensor) Set(i int, v int64) {
	if i < 0 || i >= t.length {
		panic(fmt.Sprintf("DynamicBitTensor index %d out of bounds [0, %d)", i, t.length))
	}

	needed := BitsNeeded64(v)
	if needed > t.bitWidth {
		t.Widen(needed)
	}

	storeBits(t.data, i*t.bitWidth, t.bitWidth, uint64(v))
}

// UnpackRange decodes len(dst) consecutive elements, starting at element start.
func (t *DynamicBitTensor) UnpackRange(dst []int64, start int) {
	if start < 0 || start+len(dst) > t.length {
		panic(fmt.Sprintf("UnpackRange [%d, %d) out of bounds [0, %d)", start, start+len(dst), t.length))
	}
	k, data := t.bitWidth, t.data
	off, sh := start*k, 64-uint(k)
	i := 0
	if k <= 57 { // the field and its bit offset fit in one 64-bit load
		for ; i < len(dst) && off>>3+8 <= len(data); i++ {
			dst[i] = int64(binary.LittleEndian.Uint64(data[off>>3:])>>uint(off&7)<<sh) >> sh
			off += k
		}
	}
	for ; i < len(dst); i++ {
		dst[i] = signExtend(loadBits(data, off, k), k)
		off += k
	}
}

// PackRange stores src at consecutive elements, starting at element start, and
// widens the tensor first if any value needs it.
func (t *DynamicBitTensor) PackRange(src []int64, start int) {
	if start < 0 || start+len(src) > t.length {
		panic(fmt.Sprintf("PackRange [%d, %d) out of bounds [0, %d)", start, start+len(src), t.length))
	}
	var m uint64
	for _, v := range src {
		m |= uint64(v ^ v>>63)
	}
	if need := max(bits.Len64(m)+1, 2); need > t.bitWidth {
		t.Widen(need)
	}
	k := t.bitWidth
	off := start * k
	if k > 32 {
		for _, v := range src {
			storeBits(t.data, off, k, uint64(v))
			off += k
		}
		return
	}
	// Collect bits in a 64-bit accumulator and write whole 32-bit words.
	mask := uint64(1)<<uint(k) - 1
	data, pos := t.data, off>>3
	have := uint(off & 7)
	var acc uint64
	if have > 0 {
		acc = uint64(data[pos]) & (1<<have - 1)
	}
	for _, v := range src {
		acc |= (uint64(v) & mask) << have
		if have += uint(k); have >= 32 {
			binary.LittleEndian.PutUint32(data[pos:], uint32(acc))
			acc >>= 32
			have -= 32
			pos += 4
		}
	}
	for ; have >= 8; have -= 8 {
		data[pos] = byte(acc)
		acc >>= 8
		pos++
	}
	if have > 0 {
		data[pos] = data[pos]&^(1<<have-1) | byte(acc)
	}
}

// SetInt32 writes signed 32-bit integer v at linear index i, auto-widening if needed.
func (t *DynamicBitTensor) SetInt32(i int, v int32) {
	t.Set(i, int64(v))
}

// Add accumulates delta into element i, auto-widening if the result overflows.
func (t *DynamicBitTensor) Add(i int, delta int64) int64 {
	curr := t.Get(i)
	res := curr + delta
	t.Set(i, res)
	return res
}

// Widen dynamically re-packs all elements into a wider bit-width buffer without precision loss.
func (t *DynamicBitTensor) Widen(newBitWidth int) {
	if newBitWidth <= t.bitWidth {
		return
	}
	if newBitWidth > 64 {
		newBitWidth = 64
	}

	oldValues := make([]int64, t.length)
	for i := 0; i < t.length; i++ {
		oldValues[i] = t.Get(i)
	}

	t.bitWidth = newBitWidth
	totalBytes := (t.length*newBitWidth + 7) / 8
	t.data = make([]byte, totalBytes)

	for i, v := range oldValues {
		storeBits(t.data, i*newBitWidth, newBitWidth, uint64(v))
	}
}

// loadBits returns the width-bit little-endian field that starts at bit offset off.
// A field can span up to nine bytes, so it needs one 64-bit load plus at most one byte.
func loadBits(data []byte, off, width int) uint64 {
	i, sh := off>>3, uint(off&7)
	var lo uint64
	if i+8 <= len(data) {
		lo = binary.LittleEndian.Uint64(data[i:])
	} else {
		for k := len(data) - 1; k >= i; k-- {
			lo = lo<<8 | uint64(data[k])
		}
	}
	raw := lo >> sh
	if int(sh)+width > 64 {
		raw |= uint64(data[i+8]) << (64 - sh)
	}
	return raw & (^uint64(0) >> (64 - uint(width)))
}

// storeBits overwrites the width-bit field that starts at bit offset off.
func storeBits(data []byte, off, width int, v uint64) {
	i, sh := off>>3, uint(off&7)
	mask := ^uint64(0) >> (64 - uint(width))
	v &= mask
	if i+8 <= len(data) {
		w := binary.LittleEndian.Uint64(data[i:])
		w = w&^(mask<<sh) | v<<sh
		binary.LittleEndian.PutUint64(data[i:], w)
	} else {
		m, x := mask<<sh, v<<sh
		for k := i; k < len(data) && m != 0; k++ {
			data[k] = data[k]&^byte(m) | byte(x)
			m >>= 8
			x >>= 8
		}
	}
	if int(sh)+width > 64 {
		data[i+8] = data[i+8]&^byte(mask>>(64-sh)) | byte(v>>(64-sh))
	}
}

func signExtend(raw uint64, width int) int64 {
	s := 64 - uint(width)
	return int64(raw<<s) >> s
}

// ToInt32Slice unrolls the packed tensor into a contiguous []int32 slice (for Vulkan buffer uploads).
func (t *DynamicBitTensor) ToInt32Slice() []int32 {
	out := make([]int32, t.length)
	for i := 0; i < t.length; i++ {
		out[i] = t.GetInt32(i)
	}
	return out
}

// ToInt64Slice unrolls the packed tensor into a contiguous []int64 slice without truncation.
func (t *DynamicBitTensor) ToInt64Slice() []int64 {
	out := make([]int64, t.length)
	for i := 0; i < t.length; i++ {
		out[i] = t.Get(i)
	}
	return out
}

// FromInt32Slice copies contiguous values into the tensor and updates DBW bit-depth to the minimal fit.
func (t *DynamicBitTensor) FromInt32Slice(values []int32) {
	if len(values) != t.length {
		panic(fmt.Sprintf("slice length %d does not match tensor length %d", len(values), t.length))
	}
	maxBits := 2
	for _, v := range values {
		b := BitsNeeded32(v)
		if b > maxBits {
			maxBits = b
		}
	}
	if maxBits > t.bitWidth {
		t.Widen(maxBits)
	}
	for i, v := range values {
		t.SetInt32(i, v)
	}
}

// FromInt64Slice copies contiguous 64-bit values into the tensor and updates DBW bit-depth to the minimal fit.
func (t *DynamicBitTensor) FromInt64Slice(values []int64) {
	if len(values) != t.length {
		panic(fmt.Sprintf("slice length %d does not match tensor length %d", len(values), t.length))
	}
	maxBits := t.bitWidth
	for _, v := range values {
		b := BitsNeeded64(v)
		if b > maxBits {
			maxBits = b
		}
	}
	neededBytes := (t.length*maxBits + 7) / 8
	if maxBits > t.bitWidth || len(t.data) < neededBytes {
		t.Widen(maxBits)
	}
	for i, v := range values {
		t.Set(i, v)
	}
}

// Clone returns an independent deep copy of the DynamicBitTensor.
func (t *DynamicBitTensor) Clone() *DynamicBitTensor {
	dataCopy := make([]byte, len(t.data))
	copy(dataCopy, t.data)
	shapeCopy := make([]int, len(t.shape))
	copy(shapeCopy, t.shape)
	return &DynamicBitTensor{
		shape:    shapeCopy,
		length:   t.length,
		bitWidth: t.bitWidth,
		data:     dataCopy,
	}
}

// Words returns the underlying packed bitstream as a contiguous []uint32 slice for direct GPU buffer binding.
func (t *DynamicBitTensor) Words() []uint32 {
	numWords := (len(t.data) + 3) / 4
	if numWords == 0 {
		return []uint32{0}
	}
	words := make([]uint32, numWords)
	for i := 0; i < len(t.data); i++ {
		wordIdx := i / 4
		byteInWord := i % 4
		words[wordIdx] |= uint32(t.data[i]) << (byteInWord * 8)
	}
	return words
}

// SetWords updates the packed bitstream directly from GPU-computed []uint32 words at the specified bit-width.
func (t *DynamicBitTensor) SetWords(words []uint32, bitWidth int) {
	t.bitWidth = bitWidth
	totalBytes := (t.length*bitWidth + 7) / 8
	t.data = make([]byte, totalBytes)
	for i := 0; i < totalBytes; i++ {
		wordIdx := i / 4
		byteInWord := i % 4
		if wordIdx < len(words) {
			t.data[i] = byte((words[wordIdx] >> (byteInWord * 8)) & 0xFF)
		}
	}
}
