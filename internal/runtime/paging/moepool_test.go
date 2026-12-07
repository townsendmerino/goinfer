package paging

import (
	"os"
	"path/filepath"
	"testing"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/linalg"
)

// TestExpertBufferPool_failedRefillKeepsMappedWeights: an evicted member's fields go back to the WeightMat the pool found,
// so a later refill of it that fails (Touch logs it and the forward reads on) leaves it reading its own bytes, never the
// slot it left, which another member has since refilled.
func TestExpertBufferPool_failedRefillKeepsMappedWeights(t *testing.T) {
	const rows, cols = 1, 4
	path := filepath.Join(t.TempDir(), "experts.giw")
	if err := os.WriteFile(path, []byte{1, 1, 1, 1, 2, 2, 2, 2}, 0o644); err != nil {
		t.Fatal(err)
	}
	scales := []float32{1}
	w1 := linalg.WrapInt8([]int8{1, 1, 1, 1}, scales, rows, cols, false) // expert 1 as the mapping holds it (file bytes 0..3)
	w2 := linalg.WrapInt8([]int8{2, 2, 2, 2}, scales, rows, cols, false) // expert 2 (file bytes 4..7)
	k1, k2 := unsafe.Pointer(&w1), unsafe.Pointer(&w2)
	pool, err := NewExpertBufferPool(path, []PoolMember{
		{Key: k1, Fields: []ExpertField{NewInt8ExpertField(&w1, 0, 4, scales, rows, cols)}},
		{Key: k2, Fields: []ExpertField{NewInt8ExpertField(&w2, 4, 4, scales, rows, cols)}},
	}, 4, 1) // one slot
	if err != nil {
		t.Fatal(err)
	}
	defer pool.Close()
	pager := NewTestExpertPager(nil, pool, nil)

	pager.Touch(k2) // slot 0 <- expert 2
	pager.Touch(k1) // evicts expert 2; slot 0 <- expert 1
	if q8, _, _, _ := w1.Int8(); q8[0] != 1 {
		t.Fatalf("expert 1 after its refill reads %v, want [1 1 1 1]", q8)
	}
	if err := os.Truncate(path, 4); err != nil { // expert 2's bytes become unreadable to pread
		t.Fatal(err)
	}
	pager.Touch(k2) // the refill fails and is logged; the forward reads w2

	if q8, _, _, _ := w2.Int8(); q8[0] != 2 {
		t.Errorf("after a failed refill expert 2 reads %v, want its own [2 2 2 2] (not the slot expert 1 refilled)", q8)
	}
	if q8, _, _, _ := w1.Int8(); q8[0] != 1 {
		t.Errorf("expert 1, evicted by the failed refill, reads %v, want its own [1 1 1 1]", q8)
	}
}
