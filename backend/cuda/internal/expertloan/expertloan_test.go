package expertloan

import (
	"errors"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/backend/cuda/internal/fitdecide"
)

const mib = int64(1) << 20

// terms35B is a 40-layer cache of 52 slots on an 8 GB card: 384 MiB of room, and a pass of about 0.3 MiB a row.
func terms35B() Terms {
	return Terms{Room: 384 * mib, Slots: 52, MinSlots: 26, Layers: 40, Strides: []int64{1 << 20, 128 << 10, 512 << 10, 64 << 10}, Base: 1024,
		Pass: func(rows int) int64 { return 65*mib + int64(rows)*305*1024 }}
}

// peak is the bytes of the cache at slots and one pass of rows beside it.
func (t Terms) peak(slots, rows int) int64 {
	return fitdecide.SlotRequirement(slots, t.Layers, t.Strides) + t.Pass(rows)
}

func TestTerms_loanNeverRaisesThePeak(t *testing.T) {
	tm := terms35B()
	for _, rows := range []int{1100, 1536, 2048, 3000, 4096, 16375} {
		p := tm.For(rows, MaxRows)
		if p.Rows != min(rows, MaxRows) {
			t.Errorf("%d rows: the loan's passes are %d rows, want %d", rows, p.Rows, min(rows, MaxRows))
		}
		if p.Slots < tm.MinSlots || p.Slots >= tm.Slots {
			t.Errorf("%d rows: %d slots kept of %d, want fewer and at least %d", rows, p.Slots, tm.Slots, tm.MinSlots)
		}
		if got, now := tm.peak(p.Slots, p.Rows), tm.peak(tm.Slots, tm.Base); got > now {
			t.Errorf("%d rows: %d B at the peak, an ordinary pass %d", rows, got, now)
		}
		if got, now := tm.peak(p.Slots+1, p.Rows), tm.peak(tm.Slots, tm.Base); got <= now {
			t.Errorf("%d rows: one more slot fits too: the loan takes more than the pass needs", rows)
		}
	}
}

func TestTerms_narrowsOrDeclines(t *testing.T) {
	tm := terms35B()
	tm.MinSlots = 42 // 4,096 rows would leave fewer
	if p := tm.For(16375, MaxRows); p.Rows != 2048 || p.Slots < 42 {
		t.Errorf("with at least 42 slots kept: %+v, want passes of 2,048", p)
	}
	tm.MinSlots = 52
	if p := tm.For(16375, MaxRows); p != (Plan{}) {
		t.Errorf("with every slot kept: %+v, want no loan", p)
	}
	tm = terms35B()
	tm.Room = 100 * mib // an ordinary pass's price is over the room: the room is the bound
	if p := tm.For(4096, MaxRows); p.Rows > 0 && tm.peak(p.Slots, p.Rows) > fitdecide.SlotRequirement(52, 40, tm.Strides)+tm.Room {
		t.Errorf("%+v takes more than the room", p)
	}
	tm = terms35B()
	for _, c := range []struct{ rows, limit int }{{1024, MaxRows}, {300, MaxRows}, {16375, 1024}, {16375, 256}} {
		if p := tm.For(c.rows, c.limit); p != (Plan{}) {
			t.Errorf("%d rows at most %d a pass: %+v, want no loan", c.rows, c.limit, p)
		}
	}
	if p := tm.For(16375, 2048); p.Rows != 2048 {
		t.Errorf("an operator's width of 2,048: %+v", p)
	}
	if got := []int{Narrower(4096), Narrower(3000), Narrower(100), Narrower(33)}; !slices.Equal(got, []int{2048, 1472, 50, 16}) {
		t.Errorf("Narrower: %v", got)
	}
}

// fakeCache is a cache with room for at most fits slots, whose resizes are recorded.
type fakeCache struct {
	slots, fits int
	fail        bool
	calls       []int
}

func (c *fakeCache) Slots() int { return c.slots }
func (c *fakeCache) Resize(n int) (int, error) {
	c.calls = append(c.calls, n)
	if c.fail {
		return c.slots, errors.New("no")
	}
	c.slots = min(n, c.fits)
	if c.slots < n {
		return c.slots, errors.New("short")
	}
	return c.slots, nil
}

func TestLedger_lendAndReturn(t *testing.T) {
	c := &fakeCache{slots: 52, fits: 52}
	var l Ledger
	if got := l.Lend(c, Plan{4096, 38}); got != 4096 || c.slots != 38 || l.Rows() != 4096 || l.Full(c) != 52 {
		t.Fatalf("lent: rows %d, slots %d, Rows %d, Full %d", got, c.slots, l.Rows(), l.Full(c))
	}
	if err := l.Return(c); err != nil || c.slots != 52 || l.Rows() != 0 || l.Full(c) != 52 {
		t.Fatalf("returned: %v, slots %d, Rows %d", err, c.slots, l.Rows())
	}
	n := len(c.calls)
	if got := l.Lend(c, Plan{}); got != 0 {
		t.Errorf("the zero plan lent %d rows", got)
	}
	if err := l.Return(c); err != nil || len(c.calls) != n {
		t.Errorf("the zero plan resized the cache: %v %v", err, c.calls[n:])
	}
}

func TestLedger_sharedLoanReturnsOnce(t *testing.T) {
	c := &fakeCache{slots: 52, fits: 52}
	var l Ledger
	l.Lend(c, Plan{4096, 38})
	if got := l.Lend(c, Plan{2048, 47}); got != 4096 || c.slots != 38 {
		t.Errorf("a second prefill: %d rows, %d slots; want it to share the loan", got, c.slots)
	}
	if l.Return(c); c.slots != 38 || l.Rows() != 4096 {
		t.Errorf("the first return gave the memory back under the other prefill: %d slots", c.slots)
	}
	if l.Return(c); c.slots != 52 {
		t.Errorf("the last return left %d slots", c.slots)
	}
}

func TestLedger_failures(t *testing.T) {
	c := &fakeCache{slots: 52, fits: 52, fail: true}
	var l Ledger
	if got := l.Lend(c, Plan{4096, 38}); got != 0 || l.Rows() != 0 {
		t.Errorf("a refused resize lent %d rows", got)
	}
	if err := l.Return(c); err != nil || c.slots != 52 {
		t.Errorf("after a refused loan: %v, %d slots", err, c.slots)
	}
	// Memory taken by someone else during the loan: the cache comes back short, and whole at a later return.
	c = &fakeCache{slots: 52, fits: 52}
	l = Ledger{}
	l.Lend(c, Plan{4096, 38})
	c.fits = 45
	if err := l.Return(c); err == nil || c.slots != 45 || l.Full(c) != 52 {
		t.Errorf("short of memory: %v, %d slots, full %d", err, c.slots, l.Full(c))
	}
	c.fits = 52
	l.Lend(c, Plan{})
	if err := l.Return(c); err != nil || c.slots != 52 {
		t.Errorf("the next return: %v, %d slots, want 52", err, c.slots)
	}
}

func TestLedger_recall(t *testing.T) {
	c := &fakeCache{slots: 52, fits: 52}
	var l Ledger
	l.Lend(c, Plan{4096, 38})
	l.Recall(c)
	if c.slots != 52 || l.Rows() != 0 {
		t.Fatalf("recalled: %d slots, rows %d", c.slots, l.Rows())
	}
	c.slots = 20 // the caller sizes the cache itself
	if err := l.Return(c); err != nil || c.slots != 20 {
		t.Errorf("the prefill's return undid the caller's size: %v, %d slots", err, c.slots)
	}
	if got := l.Lend(c, Plan{2048, 15}); got != 2048 {
		t.Errorf("a loan after the recall: %d rows", got)
	}
	if l.Return(c); c.slots != 20 {
		t.Errorf("it came back to %d slots, want the caller's 20", c.slots)
	}
}
