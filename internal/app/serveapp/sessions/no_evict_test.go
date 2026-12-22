package sessions

import (
	"errors"
	"testing"
)

func TestLRU_AcquireNoEvict_DeclinesWithoutMutatingMainSlots(t *testing.T) {
	// 1-slot LRU holding an idle main session -> AcquireNoEvict declines without mutating order or busy.
	s0 := new(session)
	l1 := New(nil, 1, 0, "fp")
	l1.order = []*session{s0}
	if got, err := l1.AcquireNoEvict([]int{1, 2, 3}); !errors.Is(err, ErrKVNoEvictDeclined) || got != nil {
		t.Fatalf("1-slot idle main: AcquireNoEvict = (%v, %v), want (nil, ErrKVNoEvictDeclined)", got, err)
	}
	if len(l1.Order()) != 1 || l1.Order()[0] != s0 || l1.Busy(s0) || l1.Ephemeral(s0) {
		t.Fatalf("1-slot main state mutated after declined AcquireNoEvict")
	}
	l1.Checkin(nil) // nil checkin must be safe

	// 1-slot LRU holding a busy main session -> AcquireNoEvict declines cleanly.
	l1.checkout(s0)
	if got, err := l1.AcquireNoEvict([]int{4, 5, 6}); !errors.Is(err, ErrKVNoEvictDeclined) || got != nil {
		t.Fatalf("1-slot busy main: AcquireNoEvict = (%v, %v), want (nil, ErrKVNoEvictDeclined)", got, err)
	}
	if !l1.Busy(s0) {
		t.Fatalf("busy flag cleared by declined AcquireNoEvict")
	}

	// 2-slot LRU holding two main sessions -> AcquireNoEvict declines without mutating either.
	s1 := new(session)
	l2 := New(nil, 2, 0, "fp")
	l2.order = []*session{s0, s1}
	if got, err := l2.AcquireNoEvict([]int{7, 8, 9}); !errors.Is(err, ErrKVNoEvictDeclined) || got != nil {
		t.Fatalf("2-slot two mains: AcquireNoEvict = (%v, %v), want (nil, ErrKVNoEvictDeclined)", got, err)
	}
	if len(l2.Order()) != 2 || l2.Order()[0] != s0 || l2.Order()[1] != s1 {
		t.Fatalf("2-slot main order mutated after declined AcquireNoEvict")
	}

	// 2-slot LRU holding 1 main + 1 BUSY ephemeral -> AcquireNoEvict declines cleanly (cannot touch main or busy ephemeral).
	l2.ephemeral = map[*session]bool{s1: true}
	l2.checkout(s1)
	if got, err := l2.AcquireNoEvict([]int{10, 11, 12}); !errors.Is(err, ErrKVNoEvictDeclined) || got != nil {
		t.Fatalf("2-slot main + busy ephemeral: AcquireNoEvict = (%v, %v), want (nil, ErrKVNoEvictDeclined)", got, err)
	}
	if l2.Busy(s0) || !l2.Busy(s1) {
		t.Fatalf("busy flags mutated after declined AcquireNoEvict")
	}
}
