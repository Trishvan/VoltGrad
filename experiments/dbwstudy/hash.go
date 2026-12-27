package main

import (
	"encoding/binary"
	"fmt"
	"hash"
	"hash/fnv"
)

type wh struct{ h hash.Hash64 }

func newHash() *wh { return &wh{fnv.New64a()} }
func (w *wh) add(v int64) {
	var b [8]byte
	binary.LittleEndian.PutUint64(b[:], uint64(v))
	w.h.Write(b[:])
}
func (w *wh) String() string { return fmt.Sprintf("%016x", w.h.Sum64()) }
