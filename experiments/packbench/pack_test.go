// Package packbench measures what packed storage costs on a CPU.
//
//	go test -bench . -count 10 ./experiments/packbench
package packbench

import (
	"encoding/binary"
	"fmt"
	"math/rand"
	"testing"

	. "github.com/Trishvan/VoltGrad/voltgrad/core"
)

const in, out = 784, 128

var sink int64

func weights(k int) ([]int32, *DynamicBitTensor, []int32) {
	r := rand.New(rand.NewSource(1))
	w := make([]int32, in*out)
	for i := range w {
		w[i] = int32(r.Int63n(1<<k) - 1<<(k-1))
	}
	w[0] = int32(1<<(k-1) - 1)
	t := NewDynamicBitTensor([]int{out, in}, 2)
	t.FromInt32Slice(w)
	x := make([]int32, in)
	for i := range x {
		x[i] = int32(r.Intn(65536))
	}
	return w, t, x
}

// bitLoopGet is DynamicBitTensor.Get as shipped in commit 2b4ed29: one iteration per bit.
func bitLoopGet(data []byte, i, width int) int64 {
	off := i * width
	var raw uint64
	for b := 0; b < width; b++ {
		raw |= uint64((data[(off+b)/8]>>((off+b)%8))&1) << b
	}
	if raw&(1<<(width-1)) != 0 {
		raw |= ^((uint64(1) << width) - 1)
	}
	return int64(raw)
}

func bytesOf(t *DynamicBitTensor) []byte {
	ws := t.Words()
	b := make([]byte, 4*len(ws))
	for i, w := range ws {
		b[4*i], b[4*i+1], b[4*i+2], b[4*i+3] = byte(w), byte(w>>8), byte(w>>16), byte(w>>24)
	}
	return b
}

// BenchmarkGEMV times one 128x784 matrix-vector product with 64-bit accumulation.
func BenchmarkGEMV(b *testing.B) {
	for _, k := range []int{8, 11, 14, 17, 18} {
		w, t, x := weights(k)
		b.Run(fmt.Sprintf("int32/k=%d", k), func(b *testing.B) {
			for n := 0; n < b.N; n++ {
				for r := 0; r < out; r++ {
					row := w[r*in : r*in+in]
					var s int64
					for c, v := range row {
						s += int64(v) * int64(x[c])
					}
					sink += s
				}
			}
		})
		b.Run(fmt.Sprintf("word/k=%d", k), func(b *testing.B) {
			for n := 0; n < b.N; n++ {
				y, _ := MatMulVec64(t, x, 16)
				sink += int64(y[0])
			}
		})
		d := bytesOf(t)
		// tight: the same 64-bit load and shift, inlined into the product loop
		b.Run(fmt.Sprintf("tight/k=%d", k), func(b *testing.B) {
			pad := append(append([]byte{}, d...), make([]byte, 8)...)
			sh := uint(64 - k)
			for n := 0; n < b.N; n++ {
				off := 0
				for r := 0; r < out; r++ {
					var s int64
					for _, xv := range x {
						u := binary.LittleEndian.Uint64(pad[off>>3:]) >> uint(off&7)
						s += (int64(u<<sh) >> sh) * int64(xv)
						off += k
					}
					sink += s
				}
			}
		})
		b.Run(fmt.Sprintf("bitloop/k=%d", k), func(b *testing.B) {
			for n := 0; n < b.N; n++ {
				for r := 0; r < out; r++ {
					var s int64
					for c := 0; c < in; c++ {
						s += bitLoopGet(d, r*in+c, k) * int64(x[c])
					}
					sink += s
				}
			}
		})
	}
}

// BenchmarkWiden times one repack of 803,072 parameters from 17 to 18 bits.
func BenchmarkWiden(b *testing.B) {
	const n = 803072
	t := NewDynamicBitTensor([]int{n}, 17)
	for i := 0; i < n; i++ {
		t.Set(i, int64(i%65536)-32768)
	}
	for i := 0; i < b.N; i++ {
		b.StopTimer()
		c := t.Clone()
		b.StartTimer()
		c.Widen(18)
	}
}

// BenchmarkUpdate times one momentum step on 100,352 parameters: packed DBW against plain int32.
func BenchmarkUpdate(b *testing.B) {
	w, t, _ := weights(17)
	n := len(w)
	r := rand.New(rand.NewSource(2))
	g := NewDynamicBitTensor([]int{n}, 2)
	gs := make([]int64, n)
	for i := range gs {
		gs[i] = r.Int63n(4001) - 2000
		g.Set(i, gs[i])
	}
	b.Run("packed", func(b *testing.B) {
		p, v := t.Clone(), NewDynamicBitTensor([]int{n}, 2)
		cfg := DefaultOptimizerConfig()
		cfg.Rounding = RoundNearest
		o := NewDynamicBitOptimizerWithVelocities(cfg, nil)
		for i := 0; i < b.N; i++ {
			o.StepParamCPU(0, p, g, v)
		}
	})
	b.Run("int32", func(b *testing.B) {
		p, v := append([]int32{}, w...), make([]int32, n)
		for i := 0; i < b.N; i++ {
			for j := range p {
				nv := (58982*int64(v[j]) + 6554*gs[j] + 32768) >> 16
				v[j] = int32(nv)
				p[j] -= int32((655*nv + 32768) >> 16)
			}
		}
	})
}
